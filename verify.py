#!/usr/bin/env python3
"""Pure-stdlib verifier and analyzer for PC-12231 partial-result submission.

Recomputes every metric from scrubbed compressed solver outputs under data/,
verifies data/manifest.json SHA-256 integrity, enforces physical and numerical
invariants across all 512 original runs + RK3 differential/convergence runs +
resolved n=64 signed-vs-absolute check, runs 8 fail-closed tamper tests, and
writes summary.json deterministically.
"""
import gzip
import hashlib
import json
import math
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
EXPECTED_ORIG_SOLVE_SHA256 = (
    "098afe8ab631060429218c6ac3f72334049adcb5c4e5c5eba13a129b857e1698"
)
T_STAT_MIN = 8.0


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_gzip_content(path):
    h = hashlib.sha256()
    with gzip.open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_gz_json(name):
    with gzip.open(os.path.join(DATA, name), "rt", encoding="utf-8") as f:
        return json.load(f)


def mean_se(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var / n)


def she_leveque_1994(p):
    """She & Leveque (1994), PRL 72, 336: zeta_p = p/9 + 2*(1 - (2/3)^(p/3))."""
    return p / 9.0 + 2.0 * (1.0 - (2.0 / 3.0) ** (p / 3.0))


def lagrange3_deriv(r0, y0, r1, y1, r2, y2):
    """Derivative of the unique quadratic through (r0,y0),(r1,y1),(r2,y2) at r1."""
    return (
        y0 * (r1 - r2) / ((r0 - r1) * (r0 - r2))
        + y1 * (2.0 * r1 - r0 - r2) / ((r1 - r0) * (r1 - r2))
        + y2 * (r1 - r0) / ((r2 - r0) * (r2 - r1))
    )


def verify_manifest(manifest, data_dir):
    files = manifest.get("files", [])
    if len(files) < 8:
        raise AssertionError(f"Expected >=8 data files in manifest, got {len(files)}")
    for entry in files:
        p = os.path.join(data_dir, entry["name"])
        if not os.path.isfile(p):
            raise AssertionError(f"Missing data file: {entry['name']}")
        sz = os.path.getsize(p)
        dig = sha256_file(p)
        if sz != entry["bytes"]:
            raise AssertionError(f"Byte mismatch for {entry['name']}: {sz} != {entry['bytes']}")
        if dig != entry["sha256"]:
            raise AssertionError(f"SHA-256 mismatch for {entry['name']}: {dig} != {entry['sha256']}")


def check_orig_ensemble_invariants(shards):
    """Check structural and physical invariants across all 512 original runs."""
    total = 0
    failed = 0
    truncated = 0
    max_div = 0.0
    max_budget = 0.0
    max_rel_budget = 0.0
    max_budget_id_err = 0.0
    max_parseval_eu = 0.0
    max_abs_s1 = 0.0
    min_f4_violation = 0.0
    groups = defaultdict(list)

    for sh in shards:
        failed += sh["failed"]
        if sh["problem"] != "PC-12231":
            raise AssertionError(f"Unexpected problem label: {sh['problem']}")
        if sh["failed"] != 0:
            raise AssertionError(f"Non-zero failed count in shard {sh['task']}: {sh['failed']}")
        if len(sh["cases"]) != 128:
            raise AssertionError(f"Expected 128 cases in shard {sh['task']}, got {len(sh['cases'])}")
        for c in sh["cases"]:
            total += 1
            if c.get("failed"):
                raise AssertionError("Failed case present")
            if not c["reached_target"]:
                truncated += 1
            groups[(c["case"], c["n"])].append(c)
            init = c["initial"]
            for s in c["samples"]:
                if s["div_max"] > 1e-13:
                    raise AssertionError(f"Divergence exceeded bound: {s['div_max']:.3e}")
                max_div = max(max_div, s["div_max"])
                bud_calc = s["Ek"] + s["Eb"] + s["Ep"] - init - s["input"] + s["viscous"] + s["ohmic"] + s["anisotropic"] + s["drag"]
                id_err = abs(bud_calc - s["budget_error"])
                if id_err > 1e-6:
                    raise AssertionError(f"Budget identity mismatch: {id_err:.3e}")
                max_budget_id_err = max(max_budget_id_err, id_err)
                max_budget = max(max_budget, abs(s["budget_error"]))
                max_rel_budget = max(max_rel_budget, abs(s["budget_error"]) / max(init + s["input"], 1e-12))
                eu_sum = sum(s["Eu_k"])
                pe = abs(eu_sum - s["Ek"]) / max(s["Ek"], 1e-30)
                if pe > 1e-5:
                    raise AssertionError(f"Spectral sum(Eu_k) != Ek: {pe:.3e}")
                max_parseval_eu = max(max_parseval_eu, pe)
                for arr in s["longitudinal_raw_moments"].values():
                    if abs(arr[0]) > 1e-13:
                        raise AssertionError(f"Translational invariance violated: |S1|={abs(arr[0]):.3e}")
                    max_abs_s1 = max(max_abs_s1, abs(arr[0]))
                    # Lyapunov / Cauchy-Schwarz moment inequalities for even moments
                    s2, s4, s6, s8, s10 = arr[1], arr[3], arr[5], arr[7], arr[9]
                    if s2 <= 0 or s4 < s2 * s2 * (1.0 - 1e-12):
                        min_f4_violation = s4 / max(s2 * s2, 1e-300)
                        raise AssertionError(f"Cauchy-Schwarz violated: F4={min_f4_violation:.4f} < 1")
                    if not (s2 ** 0.5 <= s4 ** 0.25 * (1 + 1e-9)
                            and s4 ** 0.25 <= s6 ** (1/6) * (1 + 1e-9)
                            and s6 ** (1/6) <= s8 ** 0.125 * (1 + 1e-9)
                            and s8 ** 0.125 <= s10 ** 0.1 * (1 + 1e-9)):
                        raise AssertionError("Lyapunov inequality S_{2m}^{1/2m} monotonicity violated")

    if total != 512 or truncated != 0:
        raise AssertionError(f"Ensemble completeness check failed: total={total}, truncated={truncated}")
    if len(groups) != 16 or any(len(v) != 32 for v in groups.values()):
        raise AssertionError("Expected 16 (case, n) groups with 32 realizations each")
    if max_budget > 2e-2 or max_rel_budget > 2e-3:
        raise AssertionError(f"Original Euler budget error exceeded audit envelope: {max_budget:.3e}")

    return groups, {
        "total_runs": total,
        "failed_runs": failed,
        "truncated_runs": truncated,
        "max_div": max_div,
        "max_budget_error": max_budget,
        "max_rel_budget_error": max_rel_budget,
        "max_budget_identity_err": max_budget_id_err,
        "max_parseval_eu_rel_err": max_parseval_eu,
        "max_abs_S1": max_abs_s1,
    }


def analyze_group(cs):
    ci = cs[0]["case"]
    n = cs[0]["n"]
    nu = cs[0]["nu"]
    eps_f = cs[0]["epsilon"]
    dx = 2.0 * math.pi / n
    kmax_iso = (n - 1) // 3
    ds = sorted(int(k) for k in cs[0]["samples"][0]["longitudinal_raw_moments"].keys())

    eps_reps, drag_reps, ek_reps, L_reps, buds, relbuds = [], [], [], [], [], []
    tails, pilows, tkz0s, ekz0_ratios = [], [], [], []
    ek_w1, ek_w2 = [], []
    per_rep_sf = []

    for c in cs:
        ss = c["samples"]
        init = c["initial"]
        buds.append(max(abs(s["budget_error"]) for s in ss))
        relbuds.append(max(abs(s["budget_error"]) / max(init + s["input"], 1e-12) for s in ss))
        win = [s for s in ss if s["t"] >= T_STAT_MIN]
        w1 = [s for s in ss if T_STAT_MIN <= s["t"] <= 13.6]
        w2 = [s for s in ss if s["t"] > 13.6]
        ek_w1.append(sum(s["Ek"] for s in w1) / len(w1))
        ek_w2.append(sum(s["Ek"] for s in w2) / len(w2))
        dt_w = win[-1]["t"] - win[0]["t"]
        eps_reps.append((win[-1]["viscous"] - win[0]["viscous"]) / dt_w)
        drag_reps.append((win[-1]["drag"] - win[0]["drag"]) / dt_w)
        ek_reps.append(sum(s["Ek"] for s in win) / len(win))
        L_reps.append(
            sum(
                (3.0 * math.pi / 4.0)
                * sum(s["Eu_k"][k] / k for k in range(1, len(s["Eu_k"])) if s["Eu_k"][k] > 0.0)
                / sum(s["Eu_k"][1:])
                for s in win
            )
            / len(win)
        )
        rep_sf = {}
        for d in ds:
            arrs = [s["longitudinal_raw_moments"][str(d)] for s in win]
            rep_sf[d] = [sum(a[p] for a in arrs) / len(arrs) for p in range(10)]
        per_rep_sf.append(rep_sf)
        for s in win:
            Eu = s["Eu_k"]
            k2E = [k * k * Eu[k] for k in range(len(Eu))]
            tails.append(k2E[kmax_iso] / max(max(k2E), 1e-30))
            pilows.append(s["Pi_below_forcing"])
            tkz0s.append(s["T_to_kz0"])
            ekz0_ratios.append(s["E_kz0"] / s["Ek"])

    eps_m, eps_se = mean_se(eps_reps)
    drag_m, drag_se = mean_se(drag_reps)
    ek_m, ek_se = mean_se(ek_reps)
    L_m, L_se = mean_se(L_reps)
    w1_m, _ = mean_se(ek_w1)
    w2_m, _ = mean_se(ek_w2)
    u_rms = math.sqrt(2.0 * ek_m / 3.0)
    lam = math.sqrt(15.0 * nu * u_rms * u_rms / eps_m)
    Re_lam = u_rms * lam / nu
    Re_L = u_rms * L_m / nu
    eta = (nu ** 3 / eps_m) ** 0.25
    k_eta = 1.0 / eta
    res_ratio = kmax_iso / k_eta
    tail_m = sum(tails) / len(tails)
    if res_ratio >= 1.30 and tail_m <= 0.01:
        tier = "resolved"
    elif res_ratio >= 0.95:
        tier = "borderline"
    else:
        tier = "under_resolved"

    sf_m, sf_se = {}, {}
    for d in ds:
        sf_m[d], sf_se[d] = [], []
        for p in range(10):
            m, se = mean_se([rep[d][p] for rep in per_rep_sf])
            sf_m[d].append(m)
            sf_se[d].append(se)

    # Karman-Howarth balance at d=1 (even-quartic S2 = a*r^2 + b*r^4) and d=2..8 (3-pt Lagrange)
    s2_1, s2_2 = sf_m[1][1], sf_m[2][1]
    a_coeff = (16.0 * s2_1 - s2_2) / (12.0 * dx * dx)
    b_coeff = (s2_2 - 4.0 * s2_1) / (12.0 * dx ** 4)
    dS2_d1 = 2.0 * a_coeff * dx + 4.0 * b_coeff * dx ** 3
    kh_d1 = (-sf_m[1][2] + 6.0 * nu * dS2_d1) / (0.8 * eps_m * dx)
    eps_grad_ratio = (15.0 * nu * a_coeff) / eps_m

    kh_table = []
    peak_comp_s3 = 0.0
    for idx, d in enumerate(ds):
        r = d * dx
        comp_s3 = -sf_m[d][2] / (eps_m * r)
        peak_comp_s3 = max(peak_comp_s3, comp_s3)
        if d == 1:
            kh_val = kh_d1
        elif idx < len(ds) - 1:
            r0, r1, r2 = ds[idx - 1] * dx, r, ds[idx + 1] * dx
            dS2 = lagrange3_deriv(r0, sf_m[ds[idx - 1]][1], r1, sf_m[d][1], r2, sf_m[ds[idx + 1]][1])
            kh_val = (-sf_m[d][2] + 6.0 * nu * dS2) / (0.8 * eps_m * r)
        else:
            kh_val = None
        s2 = sf_m[d][1]
        kh_table.append({
            "d": d,
            "r": round(r, 6),
            "r_over_eta": round(r / eta, 4),
            "neg_S3_over_eps_r": round(comp_s3, 6),
            "kh_ratio": round(kh_val, 6) if kh_val is not None else None,
            "skew": round(sf_m[d][2] / s2 ** 1.5, 6),
            "F4": round(sf_m[d][3] / s2 ** 2, 5),
            "F6": round(sf_m[d][5] / s2 ** 3, 4),
            "F8": round(sf_m[d][7] / s2 ** 4, 3),
            "F10": round(sf_m[d][9] / s2 ** 5, 2),
            "rel_se_S10": round(sf_se[d][9] / sf_m[d][9], 5),
        })

    # Realization-level S_10(d=1) outlier diagnostic
    s10_d1_reps = sorted(rep[1][9] for rep in per_rep_sf)
    s10_d1_med = 0.5 * (s10_d1_reps[len(s10_d1_reps) // 2 - 1] + s10_d1_reps[len(s10_d1_reps) // 2])
    s10_d1_rel_se = sf_se[1][9] / sf_m[1][9]
    s10_d1_max_over_med = s10_d1_reps[-1] / s10_d1_med

    # Local relative scaling (ESS w.r.t. S_2 and signed |S_3|) at d=2->3 with jackknife SE
    def pair_slopes(sf_dict, d0, d1):
        dl2 = math.log(sf_dict[d1][1]) - math.log(sf_dict[d0][1])
        dl3 = math.log(abs(sf_dict[d1][2])) - math.log(abs(sf_dict[d0][2]))
        z_over_z2 = {str(p): (math.log(abs(sf_dict[d1][p - 1])) - math.log(abs(sf_dict[d0][p - 1]))) / dl2 for p in range(3, 11)}
        z_over_z3 = {str(p): (math.log(abs(sf_dict[d1][p - 1])) - math.log(abs(sf_dict[d0][p - 1]))) / dl3 for p in range(2, 11) if p != 3}
        return z_over_z2, z_over_z3

    z2_d23, z3_d23 = pair_slopes(sf_m, 2, 3)
    # Leave-one-out jackknife SE across 32 independent realizations
    nr = len(per_rep_sf)
    jk_z2 = defaultdict(list)
    jk_z3 = defaultdict(list)
    for skip in range(nr):
        loo = {}
        for d in (2, 3):
            loo[d] = [sum(per_rep_sf[r][d][p] for r in range(nr) if r != skip) / (nr - 1) for p in range(10)]
        jz2, jz3 = pair_slopes(loo, 2, 3)
        for k, v in jz2.items():
            jk_z2[k].append(v)
        for k, v in jz3.items():
            jk_z3[k].append(v)

    def jk_se(vals):
        mu = sum(vals) / len(vals)
        return math.sqrt(((nr - 1) / nr) * sum((x - mu) ** 2 for x in vals))

    # Also store signed odd-moment sign check across all d
    odd_signs_all_neg = {
        str(p): all(sf_m[d][p - 1] < 0.0 for d in ds) for p in (3, 5, 7, 9)
    }

    s1 = sf_m[1]
    return {
        "case": ci,
        "n": n,
        "reps": nr,
        "nu": nu,
        "eps_forcing": eps_f,
        "kmax_iso": kmax_iso,
        "tier": tier,
        "Ek_mean": round(ek_m, 6),
        "Ek_se": round(ek_se, 6),
        "Ek_drift_pct": round((w2_m - w1_m) / w1_m * 100.0, 3),
        "eps_nu": round(eps_m, 6),
        "eps_nu_se": round(eps_se, 6),
        "eps_drag": round(drag_m, 6),
        "drag_fraction": round(drag_m / (eps_m + drag_m), 5),
        "eta": round(eta, 6),
        "k_eta": round(k_eta, 4),
        "kmax_over_keta": round(res_ratio, 4),
        "tail_k2E": round(tail_m, 6),
        "L_int": round(L_m, 5),
        "lambda": round(lam, 5),
        "Re_L": round(Re_L, 2),
        "Re_lambda": round(Re_lam, 2),
        "u_rms": round(u_rms, 5),
        "max_budget_error": round(max(buds), 7),
        "max_rel_budget_error": round(max(relbuds), 7),
        "Pi_below_forcing_mean": round(sum(pilows) / len(pilows), 6),
        "T_to_kz0_mean": round(sum(tkz0s) / len(tkz0s), 6),
        "E_kz0_over_Ek": round(sum(ekz0_ratios) / len(ekz0_ratios), 5),
        "r1_over_eta": round(dx / eta, 4),
        "skew_d1": round(s1[2] / s1[1] ** 1.5, 5),
        "F4_d1": round(s1[3] / s1[1] ** 2, 4),
        "F6_d1": round(s1[5] / s1[1] ** 3, 3),
        "F8_d1": round(s1[7] / s1[1] ** 4, 2),
        "F10_d1": round(s1[9] / s1[1] ** 5, 1),
        "S10_d1_rel_se": round(s10_d1_rel_se, 5),
        "S10_d1_max_over_med": round(s10_d1_max_over_med, 4),
        "kh_d1": round(kh_d1, 5),
        "kh_d2": kh_table[1]["kh_ratio"],
        "eps_grad_ratio": round(eps_grad_ratio, 5),
        "peak_neg_S3_over_eps_r": round(peak_comp_s3, 5),
        "odd_signs_all_neg": odd_signs_all_neg,
        "ess_z_over_z2_d23": {k: {"val": round(v, 5), "se": round(jk_se(jk_z2[k]), 5)} for k, v in sorted(z2_d23.items(), key=lambda kv: int(kv[0]))},
        "ess_z_over_z3_d23": {k: {"val": round(v, 5), "se": round(jk_se(jk_z3[k]), 5)} for k, v in sorted(z3_d23.items(), key=lambda kv: int(kv[0]))},
        "profile": kh_table,
    }, per_rep_sf


def check_kh_and_resolved_physics(group_stats):
    resolved_keys = [(0, 72), (0, 96), (1, 96), (4, 96)]
    actual_resolved = sorted((g["case"], g["n"]) for g in group_stats if g["tier"] == "resolved")
    if actual_resolved != resolved_keys:
        raise AssertionError(f"Unexpected resolved tier: {actual_resolved} != {resolved_keys}")
    by_key = {(g["case"], g["n"]): g for g in group_stats}
    for k in resolved_keys:
        g = by_key[k]
        if not (0.97 <= g["kh_d1"] <= 1.04):
            raise AssertionError(f"KH d=1 out of range for {k}: {g['kh_d1']}")
        if not (0.97 <= g["kh_d2"] <= 1.02):
            raise AssertionError(f"KH d=2 out of range for {k}: {g['kh_d2']}")
        if not (0.97 <= g["eps_grad_ratio"] <= 1.04):
            raise AssertionError(f"15*nu*a/eps_nu out of range for {k}: {g['eps_grad_ratio']}")
        if not (0.30 <= g["peak_neg_S3_over_eps_r"] <= 0.50):
            raise AssertionError(f"Peak -S3/(eps*r) unexpected for {k}: {g['peak_neg_S3_over_eps_r']}")
        if not all(g["odd_signs_all_neg"].values()):
            raise AssertionError(f"Odd moment sign flip in resolved group {k}: {g['odd_signs_all_neg']}")
        if g["S10_d1_rel_se"] > 0.08 or g["S10_d1_max_over_med"] > 3.0:
            raise AssertionError(f"S10(d=1) convergence failed for {k}")
        for p in (4, 6, 8, 10):
            ratio = g["ess_z_over_z2_d23"][str(p)]["val"]
            if not (ratio < p / 2.0):
                raise AssertionError(f"Expected anomalous zeta_{p}/zeta_2 < {p/2} in {k}, got {ratio}")
    # Monotonicity with Re_lambda across resolved n=96 groups: (0,96)->(1,96)->(4,96)
    g0, g1, g4 = by_key[(0, 96)], by_key[(1, 96)], by_key[(4, 96)]
    if not (g0["F4_d1"] < g1["F4_d1"] < g4["F4_d1"] and g0["F10_d1"] < g1["F10_d1"] < g4["F10_d1"]):
        raise AssertionError("Flatness monotonicity with Re_lambda failed on resolved n=96 groups")
    # Dynamical similarity check: case 1 (eps=0.125) vs case 4 (eps=0.500) at Re_lambda ~ 34-35
    if abs(g1["skew_d1"] - g4["skew_d1"]) / abs(g1["skew_d1"]) > 0.005:
        raise AssertionError("Skewness similarity failed between case 1 and case 4")
    if abs(g1["F4_d1"] - g4["F4_d1"]) / g1["F4_d1"] > 0.015:
        raise AssertionError("Flatness F4 similarity failed between case 1 and case 4")
    for p in (4, 6, 8, 10):
        r1 = g1["ess_z_over_z2_d23"][str(p)]["val"]
        r4 = g4["ess_z_over_z2_d23"][str(p)]["val"]
        if abs(r1 - r4) / r1 > 0.01:
            raise AssertionError(f"ESS similarity failed for p={p}: {r1} vs {r4}")


def compute_grid_convergence(rep_sf_map):
    out = []
    for ci in range(8):
        for d72, d96 in ((3, 4), (6, 8)):
            r = d72 * 2.0 * math.pi / 72.0
            row = {"case": ci, "d72": d72, "d96": d96, "r": round(r, 6), "moments": {}}
            for p in (2, 3, 4, 6, 8, 10):
                m72, se72 = mean_se([rep[d72][p - 1] for rep in rep_sf_map[(ci, 72)]])
                m96, se96 = mean_se([rep[d96][p - 1] for rep in rep_sf_map[(ci, 96)]])
                pct = (m96 - m72) / abs(m72) * 100.0
                z = (m96 - m72) / math.sqrt(se72 ** 2 + se96 ** 2)
                row["moments"][f"S{p}"] = {"pct": round(pct, 3), "z": round(z, 3)}
            out.append(row)
    # Resolved cases 0,1,4 must agree within |z|<=2.5; severely under-resolved case 7 must fail |z|>4.0
    for row in out:
        if row["case"] in (0, 1, 4):
            for mname, md in row["moments"].items():
                if abs(md["z"]) > 2.5:
                    raise AssertionError(f"Resolved grid mismatch case {row['case']} {mname}: z={md['z']}")
    c7_s3_z = [row["moments"]["S3"]["z"] for row in out if row["case"] == 7 and row["d72"] == 3][0]
    if abs(c7_s3_z) < 4.0:
        raise AssertionError(f"Expected large under-resolution shift for case 7 S3, got z={c7_s3_z}")
    return out


def check_diff_and_conv(dc):
    o = dc["diff_orig24"]["cases"][0]["samples"][-1]
    f = dc["diff_fix24"]["cases"][0]["samples"][-1]
    e = dc["diff_eul24"]["cases"][0]["samples"][-1]
    ek_oe = abs(o["Ek"] - e["Ek"])
    bud_oe = abs(o["budget_error"] - e["budget_error"])
    s10_oe = abs(o["longitudinal_raw_moments"]["1"][9] - e["longitudinal_raw_moments"]["1"][9])
    ek_of = abs(o["Ek"] - f["Ek"])
    ratio24 = abs(o["budget_error"]) / max(abs(f["budget_error"]), 1e-30)
    if ek_oe > 1e-8 or bud_oe > 1e-12 or s10_oe > 1e-10 or ek_of > 1e-8 or ratio24 < 30.0:
        raise AssertionError(f"n=24 differential check failed: ek_oe={ek_oe}, bud_oe={bud_oe}, ratio24={ratio24}")
    if f["herm_max"] > 1e-14 or f["div_max"] > 1e-14 or f["parseval_ke_err"] > 1e-12 or f["parseval_eps_err"] > 1e-12:
        raise AssertionError("n=24 solve_fixed invariant check failed")

    dts = ["0.025", "0.0125", "0.00625"]
    conv_rows = []
    prev_e = prev_r = None
    for dt in dts:
        be = abs(dc["conv_eul"][dt]["cases"][0]["samples"][-1]["budget_error"])
        br = abs(dc["conv_rk3"][dt]["cases"][0]["samples"][-1]["budget_error"])
        imp = be / max(br, 1e-30)
        re_f = (prev_e / be) if prev_e is not None else None
        rr_f = (prev_r / br) if prev_r is not None else None
        conv_rows.append({
            "maxdt": float(dt),
            "euler_budget_err": be,
            "rk3_budget_err": br,
            "improvement_x": round(imp, 2),
            "euler_halving_ratio": round(re_f, 3) if re_f is not None else None,
            "rk3_halving_ratio": round(rr_f, 3) if rr_f is not None else None,
        })
        prev_e, prev_r = be, br

    if conv_rows[0]["improvement_x"] < 35.0 or conv_rows[1]["improvement_x"] < 100.0 or conv_rows[2]["improvement_x"] < 400.0:
        raise AssertionError(f"RK3 improvement below expected threshold: {conv_rows}")
    if conv_rows[1]["rk3_halving_ratio"] < 6.0 or conv_rows[2]["rk3_halving_ratio"] < 6.0:
        raise AssertionError(f"RK3 convergence order below ~3: {conv_rows}")
    if conv_rows[1]["euler_halving_ratio"] > 3.0:
        raise AssertionError(f"Euler convergence ratio unexpectedly high: {conv_rows}")
    return {
        "n24_orig_vs_eul_dEk": ek_oe,
        "n24_orig_vs_eul_dBudget": bud_oe,
        "n24_orig_vs_eul_dS10_d1": s10_oe,
        "n24_orig_budget_error": o["budget_error"],
        "n24_fix_budget_error": f["budget_error"],
        "n24_budget_improvement_x": round(ratio24, 2),
        "n24_herm_max": f["herm_max"],
        "n24_div_max": f["div_max"],
        "n24_parseval_ke_err": f["parseval_ke_err"],
        "n24_parseval_eps_err": f["parseval_eps_err"],
        "n32_dt_convergence": conv_rows,
    }


def check_fixed_n64(fx, eu):
    if fx["failed"] != 0 or eu["failed"] != 0:
        raise AssertionError("Failed runs in fixed_c0_n64 or euler_c0_n64_rep0")
    b_fix_all = max(abs(s["budget_error"]) for c in fx["cases"] for s in c["samples"])
    b_fix0 = max(abs(s["budget_error"]) for s in fx["cases"][0]["samples"])
    b_eul0 = max(abs(s["budget_error"]) for s in eu["cases"][0]["samples"])
    if b_eul0 / max(b_fix0, 1e-30) < 35.0:
        raise AssertionError(f"Expected >=35x RK3 budget improvement at n=64, got {b_eul0/b_fix0:.1f}x")
    h_max = max(c["max_herm_err"] for c in fx["cases"])
    d_max = max(s["div_max"] for c in fx["cases"] for s in c["samples"])
    pk_max = max(s["parseval_ke_err"] for c in fx["cases"] for s in c["samples"])
    pe_max = max(s["parseval_eps_err"] for c in fx["cases"] for s in c["samples"])
    if h_max > 1e-14 or d_max > 1e-14 or pk_max > 1e-12 or pe_max > 1e-12:
        raise AssertionError(f"n=64 invariant failure: herm={h_max}, div={d_max}, pk={pk_max}, pe={pe_max}")

    max_even_parity_err = 0.0
    for c in fx["cases"]:
        for s in c["samples"]:
            for d, raw_arr in s["longitudinal_raw_moments"].items():
                abs_arr = s["longitudinal_abs_moments"][d]
                for p in (2, 4, 6, 8, 10):
                    rel = abs(raw_arr[p - 1] - abs_arr[p - 1]) / max(abs_arr[p - 1], 1e-300)
                    if rel > 1e-7:
                        raise AssertionError(f"Even moment parity failed p={p} d={d}: rel={rel:.3e}")
                    max_even_parity_err = max(max_even_parity_err, rel)
                for p in (1, 3, 5, 7, 9):
                    if abs(raw_arr[p - 1]) > abs_arr[p - 1] * (1.0 + 1e-12):
                        raise AssertionError(f"|S_{p}| > S_{p}^abs violated at d={d}")

    # Signed vs absolute odd-moment ratios and ESS comparison (d=2->3, t>=8)
    def avg_m(field, d, p):
        vals = [s[field][str(d)][p - 1] for c in fx["cases"] for s in c["samples"] if s["t"] >= T_STAT_MIN]
        return sum(vals) / len(vals)

    signed_over_abs = {}
    for d in (1, 2, 3, 4, 6, 8, 10):
        if str(d) not in fx["cases"][0]["samples"][0]["longitudinal_raw_moments"]:
            continue
        signed_over_abs[str(d)] = {
            f"p{p}": round(avg_m("longitudinal_raw_moments", d, p) / avg_m("longitudinal_abs_moments", d, p), 5)
            for p in (3, 5, 7, 9)
        }

    dl3_s = math.log(abs(avg_m("longitudinal_raw_moments", 3, 3))) - math.log(abs(avg_m("longitudinal_raw_moments", 2, 3)))
    dl3_a = math.log(avg_m("longitudinal_abs_moments", 3, 3)) - math.log(avg_m("longitudinal_abs_moments", 2, 3))
    ess_cmp = {}
    for p in range(2, 11):
        es = (math.log(abs(avg_m("longitudinal_raw_moments", 3, p))) - math.log(abs(avg_m("longitudinal_raw_moments", 2, p)))) / dl3_s
        ea = (math.log(avg_m("longitudinal_abs_moments", 3, p)) - math.log(avg_m("longitudinal_abs_moments", 2, p))) / dl3_a
        ess_cmp[str(p)] = {"signed_ess": round(es, 5), "abs_ess": round(ea, 5), "abs_over_signed": round(ea / es, 5)}

    return {
        "n": 64,
        "reps": len(fx["cases"]),
        "rep0_euler_max_budget_err": round(b_eul0, 7),
        "rep0_rk3_max_budget_err": round(b_fix0, 7),
        "rep0_improvement_x": round(b_eul0 / b_fix0, 2),
        "all_reps_rk3_max_budget_err": round(b_fix_all, 7),
        "max_herm_err": h_max,
        "max_div": d_max,
        "max_parseval_ke_err": pk_max,
        "max_parseval_eps_err": pe_max,
        "max_even_parity_rel_err": max_even_parity_err,
        "signed_over_abs_odd": signed_over_abs,
        "ess_signed_vs_abs_d23": ess_cmp,
    }


def expect_rejected(name, fn):
    try:
        fn()
    except AssertionError as exc:
        return {"test": name, "rejected": True, "reason": str(exc)[:110]}
    raise RuntimeError(f"FAIL-CLOSED VIOLATION: tamper test '{name}' was NOT rejected!")


def run_tamper_tests(manifest, shards, group_stats, dc, fx, eu):
    results = []

    # T1: Corrupt budget_error identity on a real sample
    def t1():
        s0 = json.loads(json.dumps(shards[0]))
        s0["cases"][0]["samples"][0]["budget_error"] += 1e-3
        check_orig_ensemble_invariants([s0] + shards[1:])
    results.append(expect_rejected("T1_budget_identity_tamper", t1))

    # T2: Violate solenoidal divergence constraint
    def t2():
        s0 = json.loads(json.dumps(shards[0]))
        s0["cases"][0]["samples"][0]["div_max"] = 1e-10
        check_orig_ensemble_invariants([s0] + shards[1:])
    results.append(expect_rejected("T2_divergence_tamper", t2))

    # T3: Violate translational invariance (S_1 != 0)
    def t3():
        s0 = json.loads(json.dumps(shards[0]))
        s0["cases"][0]["samples"][0]["longitudinal_raw_moments"]["1"][0] = 1e-8
        check_orig_ensemble_invariants([s0] + shards[1:])
    results.append(expect_rejected("T3_S1_translation_tamper", t3))

    # T4: Violate Cauchy-Schwarz / Lyapunov bound (F_4 < 1)
    def t4():
        s0 = json.loads(json.dumps(shards[0]))
        arr = s0["cases"][0]["samples"][0]["longitudinal_raw_moments"]["1"]
        arr[3] = 0.5 * arr[1] ** 2
        check_orig_ensemble_invariants([s0] + shards[1:])
    results.append(expect_rejected("T4_cauchy_schwarz_F4_tamper", t4))

    # T5: Break Karman-Howarth balance by flipping S_3 sign in resolved group (0,96)
    def t5():
        gs = json.loads(json.dumps(group_stats))
        for g in gs:
            if g["case"] == 0 and g["n"] == 96:
                g["kh_d1"] = -g["kh_d1"]
        check_kh_and_resolved_physics(gs)
    results.append(expect_rejected("T5_karman_howarth_tamper", t5))

    # T6: Violate even-moment signed-vs-absolute parity in fixed_c0_n64
    def t6():
        fx2 = json.loads(json.dumps(fx))
        fx2["cases"][0]["samples"][0]["longitudinal_abs_moments"]["1"][3] *= 1.01
        check_fixed_n64(fx2, eu)
    results.append(expect_rejected("T6_even_moment_parity_tamper", t6))

    # T7: Break dt-refinement RK3 superiority
    def t7():
        dc2 = json.loads(json.dumps(dc))
        dc2["conv_rk3"]["0.00625"]["cases"][0]["samples"][-1]["budget_error"] *= 100.0
        check_diff_and_conv(dc2)
    results.append(expect_rejected("T7_rk3_convergence_tamper", t7))

    # T8: Corrupt SHA-256 in data/manifest.json check
    def t8():
        m2 = json.loads(json.dumps(manifest))
        m2["files"][0]["sha256"] = "0" * 64
        verify_manifest(m2, DATA)
    results.append(expect_rejected("T8_manifest_sha256_tamper", t8))

    return results


def main():
    with open(os.path.join(DATA, "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    verify_manifest(manifest, DATA)

    orig_solve_sha = sha256_gzip_content(os.path.join(DATA, "solve.cpp.gz"))
    if orig_solve_sha != EXPECTED_ORIG_SOLVE_SHA256:
        raise AssertionError(f"solve.cpp SHA-256 mismatch: {orig_solve_sha}")

    shards = [load_gz_json(f"orig_results_{i}.json.gz") for i in range(4)]
    groups, orig_inv = check_orig_ensemble_invariants(shards)

    group_stats = []
    rep_sf_map = {}
    for key in sorted(groups.keys()):
        gs, rep_sf = analyze_group(groups[key])
        group_stats.append(gs)
        rep_sf_map[key] = rep_sf

    check_kh_and_resolved_physics(group_stats)
    grid_conv = compute_grid_convergence(rep_sf_map)

    dc = load_gz_json("diff_and_conv.json.gz")
    dc_summary = check_diff_and_conv(dc)

    fx = load_gz_json("fixed_c0_n64.json.gz")
    eu = load_gz_json("euler_c0_n64_rep0.json.gz")
    n64_summary = check_fixed_n64(fx, eu)

    tamper = run_tamper_tests(manifest, shards, group_stats, dc, fx, eu)

    benchmarks = {
        "K41_zeta_p": {str(p): round(p / 3.0, 5) for p in range(2, 11)},
        "K41_zeta_p_over_zeta_2": {str(p): round(p / 2.0, 5) for p in range(3, 11)},
        "SL94_zeta_p": {str(p): round(she_leveque_1994(p), 5) for p in range(2, 11)},
        "SL94_zeta_p_over_zeta_2": {str(p): round(she_leveque_1994(p) / she_leveque_1994(2), 5) for p in range(3, 11)},
        "SL94_zeta_p_over_zeta_3": {str(p): round(she_leveque_1994(p), 5) for p in range(2, 11) if p != 3},
    }

    summary = {
        "problem": "PC-12231",
        "claim": "partial result",
        "verdict": "PASS",
        "shared_fam00_solve_cpp_sha256": orig_solve_sha,
        "shared_fam00_lineage_ref": "OpenRSI-Foundation/physics-commons#7319 (PC-10640)",
        "original_ensemble_invariants": orig_inv,
        "tier_counts": {
            "resolved": sum(1 for g in group_stats if g["tier"] == "resolved"),
            "borderline": sum(1 for g in group_stats if g["tier"] == "borderline"),
            "under_resolved": sum(1 for g in group_stats if g["tier"] == "under_resolved"),
        },
        "groups": group_stats,
        "grid_convergence_n72_vs_n96": grid_conv,
        "differential_and_rk3_convergence": dc_summary,
        "resolved_n64_solve_fixed": n64_summary,
        "benchmarks": benchmarks,
        "tamper_tests": tamper,
    }

    with open(os.path.join(ROOT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    # Deterministic human-readable report
    print("PC-12231 PARTIAL-RESULT VERIFICATION REPORT")
    print("=" * 72)
    print(f"data/manifest.json: OK ({len(manifest['files'])} files, SHA-256 verified)")
    print(f"solve.cpp SHA-256:  {orig_solve_sha} (shared fam00 w/ PC-10640 #7319)")
    print(f"Original ensemble:  {orig_inv['total_runs']}/512 completed, failed={orig_inv['failed_runs']}, truncated={orig_inv['truncated_runs']}")
    print(f"Invariants:         max_div={orig_inv['max_div']:.3e}, max|S1|={orig_inv['max_abs_S1']:.3e}, max_budget_id_err={orig_inv['max_budget_identity_err']:.3e}")
    print(f"Euler budget audit: max|budget_error|={orig_inv['max_budget_error']:.4e}, max_rel={orig_inv['max_rel_budget_error']:.4e}")
    print(f"Resolution tiers:   resolved={summary['tier_counts']['resolved']} groups (128 runs), borderline={summary['tier_counts']['borderline']} (128), under_resolved={summary['tier_counts']['under_resolved']} (256)")
    print()
    print("Group   | tier           | kmax/keta | tail_k2E | Re_lam |  Skew  |   F4   |    F10  | KH(d1) | KH(d2) | -S3/er_pk")
    print("-" * 108)
    for g in group_stats:
        print(
            f"({g['case']},{g['n']:2d})  | {g['tier']:14s} | {g['kmax_over_keta']:9.3f} | {g['tail_k2E']:8.5f} "
            f"| {g['Re_lambda']:6.2f} | {g['skew_d1']:+.4f} | {g['F4_d1']:6.3f} | {g['F10_d1']:7.0f} "
            f"| {g['kh_d1']:6.4f} | {g['kh_d2']:6.4f} | {g['peak_neg_S3_over_eps_r']:9.4f}"
        )
    print()
    print("RK3 dissipation-integral fix (solve_fixed.cpp.gz):")
    print(f"  n=24 diff: orig vs eul |dEk|={dc_summary['n24_orig_vs_eul_dEk']:.2e}, |dBud|={dc_summary['n24_orig_vs_eul_dBudget']:.2e}, improvement={dc_summary['n24_budget_improvement_x']:.1f}x")
    for row in dc_summary["n32_dt_convergence"]:
        re_s = f"{row['euler_halving_ratio']:.3f}x" if row["euler_halving_ratio"] else "  -   "
        rr_s = f"{row['rk3_halving_ratio']:.3f}x" if row["rk3_halving_ratio"] else "  -   "
        print(f"  n=32 maxdt={row['maxdt']:<7g}: Euler={row['euler_budget_err']:.4e} ({re_s}), RK3={row['rk3_budget_err']:.4e} ({rr_s}), imp={row['improvement_x']:.1f}x")
    print(f"  n=64 T=19 rep=0: Euler max|bud|={n64_summary['rep0_euler_max_budget_err']:.4e}, RK3 max|bud|={n64_summary['rep0_rk3_max_budget_err']:.4e}, imp={n64_summary['rep0_improvement_x']:.1f}x")
    print(f"  n=64 4-rep invariants: herm={n64_summary['max_herm_err']:.2e}, div={n64_summary['max_div']:.2e}, parseval_ke={n64_summary['max_parseval_ke_err']:.2e}, parseval_eps={n64_summary['max_parseval_eps_err']:.2e}, even_parity={n64_summary['max_even_parity_rel_err']:.2e}")
    print()
    print("ESS local scaling zeta_p/zeta_2 (d=2->3, resolved n=96 vs K41 & SL94):")
    by_key = {(g["case"], g["n"]): g for g in group_stats}
    for p in (4, 6, 8, 10):
        c0 = by_key[(0, 96)]["ess_z_over_z2_d23"][str(p)]
        c1 = by_key[(1, 96)]["ess_z_over_z2_d23"][str(p)]
        c4 = by_key[(4, 96)]["ess_z_over_z2_d23"][str(p)]
        print(f"  p={p:2d}: (0,96)={c0['val']:.4f}+/-{c0['se']:.4f}  (1,96)={c1['val']:.4f}+/-{c1['se']:.4f}  (4,96)={c4['val']:.4f}+/-{c4['se']:.4f}  | K41={benchmarks['K41_zeta_p_over_zeta_2'][str(p)]:.3f}  SL94={benchmarks['SL94_zeta_p_over_zeta_2'][str(p)]:.3f}")
    print()
    print(f"Fail-closed tamper tests: {sum(t['rejected'] for t in tamper)}/{len(tamper)} REJECTED")
    for t in tamper:
        print(f"  [PASS] {t['test']} -> {t['reason']}")
    print()
    print(json.dumps({
        "verdict": "PASS",
        "problem": "PC-12231",
        "claim": "partial result",
        "runs_verified": 512,
        "resolved_groups": 4,
        "rk3_n64_improvement_x": n64_summary["rep0_improvement_x"],
        "tamper_rejected": f"{sum(t['rejected'] for t in tamper)}/{len(tamper)}",
    }, sort_keys=True))


if __name__ == "__main__":
    main()
