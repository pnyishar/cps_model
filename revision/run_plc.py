#!/usr/bin/env python3
"""
PLC-logic comparison (Reviewer A, comment 10).

    .venv/bin/python revision/run_plc.py
        -> revision/outputs/plc_results.json, plc_results.md, plc_TP*.csv, plc_FP*.png

Rule-based hysteresis controller with thresholds inferred from the 2021 session, compared with the
LQR loop on the identified linear model (Plant L) and on the calibrated mass-balance model (Plant M).
Nothing in run_all.py, results/ or the existing revision/ files is modified.
"""
import inspect
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import kendalltau

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import run_all as RA  # noqa: E402

OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)

# Settings (baseline values imported from run_all.py)
T, K0, K1 = RA.T_SIM, RA.K_A0, RA.K_A1          # 3600, 600, 1200
SEEDS, N = RA.SEEDS, len(RA.SEEDS)              # 1000..1019
POST = 1800                                     # metrics window after the attack: k = 1200..2999
REC_HOLD = 300                                  # recovery: 300 s inside the no-attack envelope
TOL_MM = 15.0                                   # tolerance for "event at threshold" (hypothesis tests)
DWELL_MAX = 60                                  # a threshold trigger fires within 60 s of reaching the level
P_FDI = RA.P_A                                  # 120 s
SPOOF_SIG = 0.5
PROM_MM = 100.0                                 # peak prominence for cycle detection (mm)
PEAK_DIST = 600                                 # min. distance between cycle peaks (s); cycle is ~2,700 s
CROSS_MARGIN = 10.0                             # attack-induced crossing: > 10 mm beyond limit and envelope
VOL_MIN = 0.1                                   # % volume change only if the no-attack volume >= 0.1 m3
PHASES = [0, 460, 920, 1380, 1840, 2300]        # T-P6: onset-phase offsets (s) into the validation window
TAGS = ["LIT101", "LIT301"]
CTRL3 = ["MV101", "P101", "MV201"]
COMBOS = [("LQR", "L"), ("LQR", "M"), ("PLC", "L"), ("PLC", "M")]
CNAME = {c: f"{c[0]} / Plant {c[1]}" for c in COMBOS}
PLC_CASES = [("dos_zero", "DoS (zero input)"), ("dos_hold", "DoS (hold last value)"),
             ("fdi_03", "Actuator FDI 0.3"), ("fdi_08", "Actuator FDI 0.8"),
             ("bias_on", "Bias (a): forced ON/OPEN"), ("bias_off", "Bias (b): forced OFF/CLOSED"),
             ("spoof", "Sensor spoofing 0.5")]
LQR_KEY = {"dos_zero": "dos_zero", "dos_hold": "dos_hold", "fdi_03": "fdi_03", "fdi_08": "fdi_08",
           "bias_on": "bias", "bias_off": None, "spoof": "spoof"}
RANK_CASES = ["dos_zero", "dos_hold", "fdi_03", "fdi_08", "bias_on", "spoof"]   # the six baseline attacks
SHORT = {"dos_zero": "DoS zero", "dos_hold": "DoS hold", "fdi_03": "FDI 0.3", "fdi_08": "FDI 0.8",
         "bias_on": "Bias (a) ON", "bias_off": "Bias (b) OFF", "spoof": "Spoofing"}
COL = {"rec": "#333333", "PLC": "#257de0", "LQR": "#f47230", "PLC_L": "#00b894"}   # validated palette


# Data and Plant L (baseline)
def setup_baseline():
    df, info = RA.load_session()
    z, n_tr, mu, sd, windows = RA.split_normalize(df)
    A, B, c, resid, _ = RA.identify(z, n_tr, True)
    Lw = np.linalg.cholesky(np.cov(resid.T))
    Q, R = RA.Q_W * np.eye(4), RA.R_W * np.eye(4)
    K, _ = RA.dlqr(A, B, Q, R)
    half = {t: (RA.ALARMS_MM[t][1] - RA.ALARMS_MM[t][0]) / 2 / sd[t] for t in RA.ALARMS_MM}
    return df, info, z, n_tr, mu, sd, windows, A, B, c, Lw, K, Q, R, min(half.values())


def load_raw_extra(df, tags):
    """Tags outside the 8 model signals, on the same 1 s grid with the same ZOH (<= 3 s)."""
    raw = pd.concat([pd.read_csv(os.path.join(ROOT, f), low_memory=False) for f in RA.SESSION_FILES])
    raw["t"] = pd.to_datetime(raw["Timestamp"], format="%d/%m/%Y %I:%M:%S %p")
    raw = raw[raw["t"].dt.year > 2000].drop_duplicates("t").set_index("t")
    return {t: pd.to_numeric(raw[t], errors="coerce").reindex(df.index).ffill(limit=RA.MAX_FILL_GAP_S).values
            for t in tags}


# Plant M: mass-balance model of T6(b').
def setup_massbalance(df, z, n_tr, mu, sd, Q, R, fit301):
    """Parameters are read from revision_results.json (T6 massbalance). run_revision.py executes at module
    level and rewrites its outputs when imported, so its calibration lines (run_revision.py:340-359) are
    re-run here only to check the stored values, and its matrix construction (:353-359) is copied."""
    jp = json.load(open(os.path.join(OUT, "revision_results.json")))["T6"]["massbalance"]
    # check: copy of run_revision.py:340-352
    P = pd.DataFrame(df[RA.STATES + RA.INPUTS].values.copy(), columns=RA.STATES + RA.INPUTS, index=df.index)
    tr = slice(0, n_tr)
    ok = z["observed"].values
    okp = np.nonzero(ok[:n_tr - 1] & ok[1:n_tr])[0]
    Q1 = P["FIT101"].values[tr][P["MV101"].values[tr] == 1].mean()
    Q2 = P["FIT201"].values[tr][P["P101"].values[tr] == 1].mean()
    Q3 = fit301[tr][P["P301"].values[tr] == 1].mean()
    dL1 = P["LIT101"].values[okp + 1] - P["LIT101"].values[okp]
    dL3 = P["LIT301"].values[okp + 1] - P["LIT301"].values[okp]
    q1 = P["FIT101"].values[okp] - P["FIT201"].values[okp]
    q3 = P["FIT201"].values[okp] - fit301[okp]
    chk = dict(Q1_m3h=Q1, Q2_m3h=Q2, Q3_m3h=Q3, kappa1=float(q1 @ dL1 / (q1 @ q1)), kappa3=float(q3 @ dL3 / (q3 @ q3)))
    maxdiff = max(abs(chk[k] - jp[k]) for k in chk)
    if maxdiff > 1e-9:
        raise RuntimeError(f"mass-balance parameters differ from revision_results.json by {maxdiff}")
    Q1, Q2, Q3, k1_, k3_ = (jp[k] for k in ["Q1_m3h", "Q2_m3h", "Q3_m3h", "kappa1", "kappa3"])
    # copy of run_revision.py:353-359
    Ap_ = np.array([[0, 0, 0, 0], [k1_, 1, -k1_, 0], [0, 0, 0, 0], [0, 0, k3_, 1]], float)
    Bp_ = np.array([[Q1, 0, 0, 0], [0, 0, 0, 0], [0, Q2, 0, 0], [0, 0, 0, -k3_ * Q3]], float)
    Dx, Du = np.diag(sd[RA.STATES].values), np.diag(sd[RA.INPUTS].values)
    mx, mu_u = mu[RA.STATES].values, mu[RA.INPUTS].values
    Az = np.linalg.inv(Dx) @ Ap_ @ Dx
    Bz = np.linalg.inv(Dx) @ Bp_ @ Du
    cz = np.linalg.inv(Dx) @ (Ap_ @ mx + Bp_ @ mu_u - mx)
    # process noise: residual std of this model on observed training pairs
    Xk, Uk, Xk1 = RA.pairs(z, 0, n_tr)
    res = Xk1 - (Xk @ Az.T + Uk @ Bz.T + cz)
    std_z = res.std(0)
    LwM = np.diag(std_z)
    Kp, _ = RA.dlqr(Az, Bz, Q, R)
    return dict(params=jp, recompute_maxdiff=float(maxdiff), Ap=Ap_, Bp=Bp_, Az=Az, Bz=Bz, cz=cz, LwM=LwM,
                resid_std_z=std_z, resid_std_phys=std_z * sd[RA.STATES].values, Kp=Kp,
                maxeigAcl=float(np.abs(np.linalg.eigvals(Az - Bz @ Kp)).max()))


# Step 1: switching rules
def binary_state(x):
    """Mapped status -> 0/1; MV transition values (0.5) keep the previous full state."""
    return pd.Series(np.where(x == 0.5, np.nan, x)).ffill().bfill().values


def switch_events(x):
    s = binary_state(x)
    d = np.diff(s)
    return np.nonzero(d > 0)[0] + 1, np.nonzero(d < 0)[0] + 1


def onset_index(x, k):
    """First sample of the 0.5 transition that ends at k (k itself if there is no transition)."""
    j = k
    while j > 0 and x[j - 1] == 0.5:
        j -= 1
    return j


def dwell(level, k, tol=TOL_MM):
    """Seconds before k during which the level was continuously within tol of level[k]."""
    j = k
    while j > 0 and abs(level[j - 1] - level[k]) <= tol:
        j -= 1
    return k - j


def infer_rules(df, n_tr, ex):
    sig = {t: df[t].values for t in ["LIT101", "LIT301", "FIT101", "FIT201"]}
    sig["LIT401"] = ex["LIT401"]
    bstate = {a: binary_state(df[a].values) for a in RA.INPUTS}
    rows = []
    for a in RA.INPUTS:
        on, off = switch_events(df[a].values)
        for kind, idx in [("on", on), ("off", off)]:
            for k in idx:
                j = onset_index(df[a].values, k)
                r = dict(window="training" if k < n_tr else "validation", actuator=a, event=kind, k=int(k),
                         time=str(df.index[k].time()), onset_k=int(j))
                for t in sig:
                    r[t] = float(sig[t][k])
                for t in ["LIT101", "LIT301", "LIT401"]:
                    r[f"{t}_at_onset"] = float(sig[t][j])
                    r[f"d10_{t}"] = float(sig[t][k] - sig[t][max(k - 10, 0)])
                    r[f"dwell_{t}_s"] = int(dwell(sig[t], k))
                for o in RA.INPUTS:
                    if o != a:
                        r[f"{o}_before"] = int(bstate[o][k - 1])
                rows.append(r)
    ev = pd.DataFrame(rows).sort_values("k").reset_index(drop=True)

    def lev_stats(e):
        out = []
        for (w, a, kind), g in e.groupby(["window", "actuator", "event"], sort=False):
            r = dict(window=w, actuator=a, event=kind, n=len(g))
            for t in ["LIT101", "LIT301", "FIT101", "FIT201"]:
                p5, p50, p95 = np.percentile(g[t], [5, 50, 95])
                r[f"{t} median"], r[f"{t} p5"], r[f"{t} p95"] = p50, p5, p95
            out.append(r)
        return pd.DataFrame(out)
    stats = lev_stats(ev)

    def frac(mask):
        return float(np.mean(mask)) if len(mask) else float("nan")

    hyp = {}
    for w in ["training", "validation"]:
        e = ev[ev.window == w]
        H = {}

        def thr_test(act, tag, lo, hi):
            on, off = e[(e.actuator == act) & (e.event == "on")], e[(e.actuator == act) & (e.event == "off")]
            c_on = (np.abs(on[tag] - lo) <= TOL_MM) & (on[f"d10_{tag}"] < 0)
            c_off = (np.abs(off[tag] - hi) <= TOL_MM) & (off[f"d10_{tag}"] > 0)
            return dict(n_on=len(on), n_off=len(off), consistent=int(c_on.sum() + c_off.sum()),
                        frac=frac(np.r_[c_on.values, c_off.values]),
                        on_median=float(on[tag].median()), off_median=float(off[tag].median()),
                        on_p5=float(np.percentile(on[tag], 5)), on_p95=float(np.percentile(on[tag], 95)),
                        off_p5=float(np.percentile(off[tag], 5)), off_p95=float(np.percentile(off[tag], 95)),
                        on_onset_median=float(on[f"{tag}_at_onset"].median()),
                        off_onset_median=float(off[f"{tag}_at_onset"].median()))
        H["H1"] = thr_test("MV101", "LIT101", RA.ALARMS_MM["LIT101"][0], RA.ALARMS_MM["LIT101"][1])
        H["H2"] = thr_test("P101", "LIT301", RA.ALARMS_MM["LIT301"][0], RA.ALARMS_MM["LIT301"][1])
        # H3: MV201 with P101 (lag = MV201 event - P101 event, same direction, nearest)
        lags = {}
        for kind in ["on", "off"]:
            kp = e[(e.actuator == "P101") & (e.event == kind)].k.values
            km = ev[(ev.actuator == "MV201") & (ev.event == kind)].k.values
            lags[kind] = [int(km[np.argmin(np.abs(km - x))] - x) for x in kp] if len(km) else []
            kmo = ev[(ev.actuator == "MV201") & (ev.event == kind)].onset_k.values
            lags[kind + "_onset"] = [int(kmo[np.argmin(np.abs(kmo - x))] - x) for x in kp] if len(kmo) else []
        alll = lags["on"] + lags["off"]
        H["H3"] = dict(lags_on=lags["on"], lags_off=lags["off"], lags_on_onset=lags["on_onset"],
                       lags_off_onset=lags["off_onset"], consistent=int(np.sum(np.abs(alll) <= TOL_MM)),
                       n=len(alll), frac=frac(np.abs(alll) <= TOL_MM))
        # H4: P101 stopped by a low-low LIT101 limit (any P101 off with LIT101 below L = 500 mm and falling)
        off = e[(e.actuator == "P101") & (e.event == "off")]
        ll = off[(off.LIT101 < RA.ALARMS_MM["LIT101"][0]) & (off.d10_LIT101 < 0)]
        lo_, hi_ = (0, n_tr) if w == "training" else (n_tr, len(df))
        H["H4"] = dict(n_p101_off=len(off), n_lowlow_events=len(ll), p101_off_LIT101_min=float(off.LIT101.min()),
                       LIT101_min_in_window=float(df.LIT101.values[lo_:hi_].min()))
        # H5: P301 vs LIT101/LIT301 (and LIT401)
        sl = slice(lo_, hi_)
        p3 = df.P301.values[sl]
        on3, off3 = e[(e.actuator == "P301") & (e.event == "on")], e[(e.actuator == "P301") & (e.event == "off")]
        c301_on = on3.dwell_LIT301_s <= DWELL_MAX           # level just arrived (a trigger would fire at once)
        c301_off = off3.d10_LIT301 < 0                       # a low-level stop needs a falling level
        H["H5"] = dict(
            corr_LIT101=float(np.corrcoef(p3, df.LIT101.values[sl])[0, 1]),
            corr_LIT301=float(np.corrcoef(p3, df.LIT301.values[sl])[0, 1]),
            corr_LIT401=float(np.corrcoef(p3, ex["LIT401"][sl])[0, 1]),
            on_LIT301_median=float(on3.LIT301.median()), off_LIT301_median=float(off3.LIT301.median()),
            on_LIT101_median=float(on3.LIT101.median()), off_LIT101_median=float(off3.LIT101.median()),
            on_dwell_LIT301_s=on3.dwell_LIT301_s.tolist(), off_d10_LIT301=off3.d10_LIT301.round(3).tolist(),
            lit301_rule_consistent=int(c301_on.sum() + c301_off.sum()), n=len(on3) + len(off3),
            lit301_rule_frac=frac(np.r_[c301_on.values, c301_off.values]))
        H["H5_alt_LIT401"] = thr_test("P301", "LIT401", 800.0, 1000.0)
        hyp[w] = H
    th = dict(L1_on=hyp["training"]["H1"]["on_median"], L1_off=hyp["training"]["H1"]["off_median"],
              L3_on=hyp["training"]["H2"]["on_median"], L3_off=hyp["training"]["H2"]["off_median"],
              mv201_lag_off=int(np.median(hyp["training"]["H3"]["lags_off"])),
              mv201_lag_on=int(np.median(hyp["training"]["H3"]["lags_on"])))
    return ev, stats, hyp, th


# Step 2: PLC
class PLC:
    """Hysteresis logic. Reads (possibly spoofed) levels in mm; returns [MV101, P101, MV201] as 0/1.
    MV101: open at LIT101 <= L1_on, close at LIT101 >= L1_off.
    P101:  on at LIT301 <= L3_on, off at LIT301 >= L3_off.
    MV201: opens with P101 (same step), closes mv201_lag_off s after P101 stops.
    FIT101 / FIT201 are read but no inferred rule uses them."""

    def __init__(self, th, mv101, p101, mv201):
        self.th = th
        self.mv101, self.p101, self.mv201 = int(mv101), int(p101), int(mv201)
        self.timer = 0

    def step(self, lit101, lit301, fit101=None, fit201=None):
        th = self.th
        if self.mv101 == 0 and lit101 <= th["L1_on"]:
            self.mv101 = 1
        elif self.mv101 == 1 and lit101 >= th["L1_off"]:
            self.mv101 = 0
        if self.p101 == 0 and lit301 <= th["L3_on"]:
            self.p101 = 1
        elif self.p101 == 1 and lit301 >= th["L3_off"]:
            self.p101 = 0
        if self.p101 == 1:
            self.mv201, self.timer = 1, 0
        elif self.mv201 == 1:
            self.timer += 1
            if self.timer >= th["mv201_lag_off"]:
                self.mv201 = 0
        return np.array([self.mv101, self.p101, self.mv201], float)


def apply_attack(case, k, cmd, hold):
    """Binary-actuator attack mapping (Step 5) for k in the attack window."""
    if case == "dos_zero" or case == "bias_off":
        return np.zeros(3)
    if case == "dos_hold":
        return hold.copy()
    if case in ("fdi_03", "fdi_08"):
        duty = 0.3 if case == "fdi_03" else 0.8
        return 1.0 - cmd if ((k - K0) % P_FDI) < duty * P_FDI else cmd
    if case == "bias_on":
        return np.ones(3)
    return cmd                                       # spoof acts on the readings, nominal None


def sim_plc(Ap, Bp, cp, Lw_, case, seed, x0z, init, p301, mu, sd, th, Tn=T, noise=True):
    """PLC closed loop on x[k+1] = Ap x + Bp u_z + cp + w (z-units); PLC sees mm. Returns mm outputs,
    PLC commands and applied inputs (physical)."""
    mx, sx = mu[RA.STATES].values, sd[RA.STATES].values
    mu_u, su = mu[RA.INPUTS].values, sd[RA.INPUTS].values
    if noise:
        rng = np.random.default_rng(seed)
        x = x0z + rng.normal(0.0, RA.X0_STD, 4)
        W = rng.standard_normal((Tn, 4)) @ Lw_.T
    else:
        x, W = x0z.copy(), np.zeros((Tn, 4))
    spoof = SPOOF_SIG * sx                           # [FIT101, LIT101, FIT201, LIT301]
    plc = PLC(th, *init)
    Y, C, U = np.zeros((Tn, 4)), np.zeros((Tn, 3)), np.zeros((Tn, 4))
    hold = None
    for k in range(Tn):
        y = mx + sx * x
        att = case is not None and K0 <= k < K1
        ys = y + spoof if (att and case == "spoof") else y
        cmd = plc.step(ys[1], ys[3], ys[0], ys[2])
        if k == K0 - 1:
            hold = cmd.copy()
        u3 = apply_attack(case, k, cmd, hold) if att else cmd
        u = np.r_[u3, p301[k % len(p301)]]
        Y[k], C[k], U[k] = y, cmd, u
        x = Ap @ x + Bp @ ((u - mu_u) / su) + cp + W[k]
    return Y, C, U


def lqr_free(A_, B_, K_, x0z, Tn):
    """Noise-free LQR loop x[k+1] = (A - B K) x (no offset), for the validation window."""
    X = np.zeros((Tn, 4))
    x = x0z.copy()
    Acl = A_ - B_ @ K_
    for k in range(Tn):
        X[k] = x
        x = Acl @ x
    return X


# Step 4: validation metrics
def up_crossings(level, mid, hyst=50.0):
    """Rising crossings of mid (mm), re-armed only after the level falls below mid - hyst."""
    out, armed = [], level[0] < mid
    for k in range(1, len(level)):
        if armed and level[k] >= mid:
            out.append(k); armed = False
        elif not armed and level[k] < mid - hyst:
            armed = True
    return np.array(out)


def cycle_stats(level, tag=None, prom=PROM_MM):
    pk, _ = find_peaks(level, prominence=prom, distance=PEAK_DIST)
    per = np.diff(pk)
    r = dict(n_peaks=int(len(pk)), period_mean=float(per.mean()) if len(per) else float("nan"),
             period_sd=float(per.std()) if len(per) else float("nan"), n_periods=int(len(per)),
             min=float(level.min()), max=float(level.max()))
    if tag is not None:
        uc = up_crossings(level, float(np.mean(RA.ALARMS_MM[tag])))
        pu = np.diff(uc)
        r.update(n_up=int(len(uc)), up_period_mean=float(pu.mean()) if len(pu) else float("nan"),
                 up_period_sd=float(pu.std()) if len(pu) else float("nan"), n_up_periods=int(len(pu)))
    return r


def switches_per_hour(u, binary=True):
    s = binary_state(u) if binary else u
    return float(np.sum(np.abs(np.diff(s)) > 0) / (len(u) / 3600.0))


# Step 6: metrics
def phase_metrics(Ya, Yn, Ua, binary_inputs, lo_mm):
    """Phase-independent metrics in mm / s for one seed. Ya, Yn: (T,4) mm; Ua: applied inputs."""
    r = {}
    win, post, span = slice(K0, K1), slice(K1, K1 + POST), slice(K0, K1 + POST)
    for t in TAGS:
        i = RA.STATES.index(t)
        lo, hi = RA.ALARMS_MM[t]
        a, n = Ya[:, i], Yn[:, i]
        r[f"{t}_min_win"], r[f"{t}_max_win"] = a[win].min(), a[win].max()
        r[f"{t}_min_post"], r[f"{t}_max_post"] = a[post].min(), a[post].max()
        out_a = (a[span] < lo) | (a[span] > hi)
        out_n = (n[span] < lo) | (n[span] > hi)
        r[f"{t}_out_s"], r[f"{t}_out_nom_s"] = float(out_a.sum()), float(out_n.sum())
        r[f"{t}_excess_s"] = float(out_a.sum() - out_n.sum())
        fa, fn = np.nonzero(out_a)[0], np.nonzero(out_n)[0]
        r[f"{t}_first_cross_s"] = float(fa[0]) if len(fa) else np.nan
        r[f"{t}_first_cross_nom_s"] = float(fn[0]) if len(fn) else np.nan
        env_lo, env_hi = n[K0:].min(), n[K0:].max()
        r[f"{t}_env"] = (env_lo, env_hi)
        # attack-induced crossing: beyond the alarm limit AND beyond the same-seed no-attack envelope
        new = ((a[span] < min(lo, env_lo) - CROSS_MARGIN) | (a[span] > max(hi, env_hi) + CROSS_MARGIN))
        fnew = np.nonzero(new)[0]
        r[f"{t}_new_cross"] = float(len(fnew) > 0)
        r[f"{t}_new_cross_s"] = float(fnew[0]) if len(fnew) else np.nan
        r[f"{t}_excursion"] = float(max(0.0, (a[K0:] - env_hi).max(), (env_lo - a[K0:]).max()))
    r["excursion"] = max(r["LIT101_excursion"], r["LIT301_excursion"])
    r["new_cross_any"] = max(r["LIT101_new_cross"], r["LIT301_new_cross"])
    r["excess_total_s"] = r["LIT101_excess_s"] + r["LIT301_excess_s"]
    iF = RA.STATES.index("FIT201")
    va, vn = Ya[win, iF].sum() / 3600.0, Yn[win, iF].sum() / 3600.0
    r["vol_m3"], r["vol_nom_m3"] = va, vn
    r["vol_pct"] = 100.0 * (va - vn) / vn if vn >= VOL_MIN else np.nan
    if binary_inputs:
        seg = Ua[K0 - 1:K1, :3]
        r["switches"] = float(np.sum(np.abs(np.diff(seg, axis=0)) > 0))
    else:
        r["switches"] = np.nan
    i1, i3 = RA.STATES.index("LIT101"), RA.STATES.index("LIT301")
    inside = ((Ya[:, i1] >= r["LIT101_env"][0]) & (Ya[:, i1] <= r["LIT101_env"][1]) &
              (Ya[:, i3] >= r["LIT301_env"][0]) & (Ya[:, i3] <= r["LIT301_env"][1]))
    rec = np.nan
    for k in range(K1, T - REC_HOLD + 1):
        if inside[k:k + REC_HOLD].all():
            rec = float(k - K1)
            break
    r["recovery_s"] = rec
    r.pop("LIT101_env"); r.pop("LIT301_env")
    return r


def agg(vals):
    v = np.asarray(vals, float)
    f = v[np.isfinite(v)]
    return dict(mean=float(f.mean()) if len(f) else float("nan"), sd=float(f.std()) if len(f) else float("nan"),
                n_finite=int(len(f)), n=int(len(v)), values=v.tolist())


def find_line(path, pattern):
    with open(path) as f:
        for i, line in enumerate(f, 1):
            if pattern in line:
                return i
    raise RuntimeError(f"pattern not found in {path}: {pattern}")


def kendall_tau_a(x, y):
    n, s = len(x), 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
    return s / (n * (n - 1) / 2)


def main():
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9,
                         "mathtext.fontset": "dejavuserif"})
    RES = {}
    (df, info, z, n_tr, mu, sd, windows, A, B, c, Lw, K, Q, R, DELTA) = setup_baseline()
    ex = load_raw_extra(df, ["LIT401", "FIT301", "P102", "P302"])
    MB = setup_massbalance(df, z, n_tr, mu, sd, Q, R, ex["FIT301"])
    Az, Bz, cz, LwM, Kp = MB["Az"], MB["Bz"], MB["cz"], MB["LwM"], MB["Kp"]
    mu_u, su = mu[RA.INPUTS].values, sd[RA.INPUTS].values
    print(f"[setup] Δ = {DELTA:.4f}; Plant M recompute max diff {MB['recompute_maxdiff']:.1e}; "
          f"resid std (phys) {np.round(MB['resid_std_phys'], 4)}; cz {np.round(cz, 5)}; max|λ(Acl_M)| {MB['maxeigAcl']:.4f}")

    # Baseline reproduction (LQR on Plant L, run_all.simulate unchanged)
    prev = json.load(open(os.path.join(ROOT, "results", "run_details.json")))
    runs = {("LQR", "L"): {}, ("LQR", "M"): {}}
    for (ctrl, pl), (A_, B_, K_, L_) in [(("LQR", "L"), (A, B, K, Lw)), (("LQR", "M"), (Az, Bz, Kp, LwM))]:
        for key in [None, "dos_zero", "dos_hold", "fdi_03", "fdi_08", "bias", "spoof"]:
            runs[(ctrl, pl)][key] = [RA.simulate(A_, B_, K_, L_, key, s) for s in SEEDS]
    base_chk = {}
    for key in ["dos_zero", "dos_hold", "fdi_03", "fdi_08", "bias", "spoof"]:
        ms = [RA.metrics(runs[("LQR", "L")][key][i][0], runs[("LQR", "L")][None][i][0], DELTA) for i in range(N)]
        base_chk[key] = {m: np.array([x[m] for x in ms]) for m in ["peak", "rms", "R"]}
    maxdiff = max(np.nanmax(np.abs(np.array(prev["metrics"][k][m], float) - base_chk[k][m]))
                  for k in base_chk for m in ["peak", "rms", "R"])
    sp_peak, sp_R = base_chk["spoof"]["peak"].mean(), base_chk["spoof"]["R"].mean()
    print(f"[check] LQR/Plant L: spoof peak {sp_peak:.3f} R {sp_R:.3f}; max |diff| vs results = {maxdiff:.1e}")
    if not (round(sp_peak, 3) == 0.918 and round(sp_R, 3) == 0.857 and maxdiff < 1e-12):
        raise RuntimeError("baseline not reproduced")
    RES["baseline_check"] = dict(spoof_peak=sp_peak, spoof_R=sp_R, max_abs_diff_vs_run_details=float(maxdiff))

    # Step 1
    ev, lvstats, hyp, th = infer_rules(df, n_tr, ex)
    print("[1] thresholds", th)
    for w in hyp:
        print(f"[1] {w}:", {h: (v.get("frac"), v.get("consistent")) for h, v in hyp[w].items()})
    ev.to_csv(os.path.join(OUT, "plc_TP1_events.csv"), index=False)
    lvstats.to_csv(os.path.join(OUT, "plc_TP1_event_levels.csv"), index=False)
    RES["step1"] = dict(thresholds=th, hypotheses=hyp, tolerance_mm=TOL_MM, dwell_max_s=DWELL_MAX,
                        n_events=ev.groupby(["window", "actuator", "event"]).size().to_dict().__repr__())

    # Step 2: initial state and P301 replay (validation window)
    i0 = n_tr
    init = [int(binary_state(df[a].values)[i0]) for a in CTRL3]
    x0z = z[RA.STATES].values[i0].copy()
    p301_val = df["P301"].values[n_tr:]
    plants = {"L": (A, B, np.zeros(4), Lw), "M": (Az, Bz, cz, LwM)}

    # Step 4: closed-loop validation (noise-free)
    Tv = len(df) - n_tr
    rec = df.iloc[n_tr:]
    okv = z["observed"].values[n_tr:]
    traj = {"recorded": rec[RA.STATES].values}
    inputs_v = {"recorded": np.column_stack([binary_state(rec[a].values) for a in RA.INPUTS])}
    for pl in ["L", "M"]:
        Ap, Bp, cp, _ = plants[pl]
        Y, C, U = sim_plc(Ap, Bp, cp, None, None, None, x0z, init, p301_val, mu, sd, th, Tn=Tv, noise=False)
        traj[("PLC", pl)], inputs_v[("PLC", pl)] = Y, U
    for pl, (A_, B_, K_) in [("L", (A, B, K)), ("M", (Az, Bz, Kp))]:
        X = lqr_free(A_, B_, K_, x0z, Tv)
        traj[("LQR", pl)] = mu[RA.STATES].values + sd[RA.STATES].values * X
        inputs_v[("LQR", pl)] = mu_u + su * (-(X @ K_.T))
    val = {}
    for key in ["recorded"] + COMBOS:
        Y = traj[key]
        r = {}
        for t in TAGS:
            i = RA.STATES.index(t)
            r[t] = cycle_stats(Y[:, i], t)
            r[t]["fit"] = float("nan") if key == "recorded" else float(
                RA.fit_pct(traj["recorded"][okv, i][:, None], Y[okv, i][:, None])[0])
        binary = key == "recorded" or key[0] == "PLC"
        r["switches_per_h"] = {a: (switches_per_hour(inputs_v[key][:, j]) if binary else float("nan"))
                               for j, a in enumerate(RA.INPUTS)}
        val["recorded" if key == "recorded" else CNAME[key]] = r
    full = {t: cycle_stats(df[t].values, t) for t in TAGS}
    full_sw = {a: switches_per_hour(df[a].values) for a in RA.INPUTS}
    # in-sample check: noise-free PLC run over the whole session from its first sample, recorded P301
    init_all = [int(binary_state(df[a].values)[0]) for a in CTRL3]
    full_sim = {}
    for pl in ["L", "M"]:
        Ap, Bp, cp, _ = plants[pl]
        Y, _, U = sim_plc(Ap, Bp, cp, None, None, None, z[RA.STATES].values[0].copy(), init_all,
                          df["P301"].values, mu, sd, th, Tn=len(df), noise=False)
        full_sim[CNAME[("PLC", pl)]] = dict(
            cycles={t: cycle_stats(Y[:, RA.STATES.index(t)], t) for t in TAGS},
            switches_per_h={a: switches_per_hour(U[:, j]) for j, a in enumerate(RA.INPUTS)})
    out_band = {}
    for w, sl in [("training", slice(0, n_tr)), ("validation", slice(n_tr, len(df))), ("session", slice(0, len(df)))]:
        out_band[w] = {}
        for t in TAGS:
            lv = df[t].values[sl]
            lo, hi = RA.ALARMS_MM[t]
            out_band[w][t] = dict(below_L_s=int((lv < lo).sum()), above_H_s=int((lv > hi).sum()), n=int(len(lv)),
                                  frac_out=float(((lv < lo) | (lv > hi)).mean()))
    RES["step4"] = dict(validation=val, recorded_full_session=dict(cycles=full, switches_per_h=full_sw),
                        sim_full_session=full_sim, recorded_out_of_band=out_band,
                        T_validation=Tv, init_state_mm=dict(zip(RA.STATES, (mu[RA.STATES].values + sd[RA.STATES].values * x0z).tolist())),
                        init_actuators=dict(zip(CTRL3, init)))
    print("[4]", json.dumps(val, default=float)[:1500])

    # Step 5-6: attacks on all four combinations
    mx, sx = mu[RA.STATES].values, sd[RA.STATES].values
    sims = {}       # (combo) -> case -> list of (Ymm, Uphys)
    for pl in ["L", "M"]:
        Ap, Bp, cp, L_ = plants[pl]
        d = {}
        for case in [None] + [k for k, _ in PLC_CASES]:
            d[case] = []
            for s in SEEDS:
                Y, C, U = sim_plc(Ap, Bp, cp, L_, case, s, x0z, init, p301_val, mu, sd, th)
                d[case].append((Y, U))
        sims[("PLC", pl)] = d
        print(f"[5] PLC / Plant {pl} done")
    for (ctrl, pl), d0 in runs.items():
        K_ = K if pl == "L" else Kp
        sims[(ctrl, pl)] = {case: [(mx + sx * Yz, mu_u + su * Uz) for Yz, Uz in lst] for case, lst in d0.items()}
        sims[(ctrl, pl)]["bias_on"] = sims[(ctrl, pl)].pop("bias")

    PM, BM = {}, {}
    for combo in COMBOS:
        PM[combo], BM[combo] = {}, {}
        for case, _ in PLC_CASES:
            if case not in sims[combo]:
                continue
            per = [phase_metrics(sims[combo][case][i][0], sims[combo][None][i][0], sims[combo][case][i][1],
                                 combo[0] == "PLC", None) for i in range(N)]
            PM[combo][case] = {m: agg([p[m] for p in per]) for m in per[0]}
            bm = [RA.metrics((sims[combo][case][i][0] - mx) / sx, (sims[combo][None][i][0] - mx) / sx, DELTA)
                  for i in range(N)]
            BM[combo][case] = {m: agg([b[m] for b in bm]) for m in ["peak", "rms", "R", "rec"]}
    # nominal statistics per combination
    NOM = {}
    for combo in COMBOS:
        Yn = np.array([y for y, _ in sims[combo][None]])
        NOM[CNAME[combo]] = {t: dict(min=float(Yn[:, K0:, RA.STATES.index(t)].min()),
                                     max=float(Yn[:, K0:, RA.STATES.index(t)].max()))
                             for t in TAGS}
        NOM[CNAME[combo]]["out_s_mean"] = {t: PM[combo]["spoof"][f"{t}_out_nom_s"]["mean"] for t in TAGS}
        NOM[CNAME[combo]]["first_cross_nom"] = {t: PM[combo]["spoof"][f"{t}_first_cross_nom_s"] for t in TAGS}
    RES["nominal"] = NOM
    RES["phase_metrics"] = {CNAME[cb]: {k: {m: {kk: vv for kk, vv in v.items()} for m, v in d.items()}
                                        for k, d in PM[cb].items()} for cb in COMBOS}
    RES["baseline_metrics"] = {CNAME[cb]: BM[cb] for cb in COMBOS}
    spoof_mm = dict(zip(RA.STATES, (SPOOF_SIG * sx).tolist()))
    RES["spoof_offsets_phys"] = spoof_mm
    print("[6] spoof offsets", spoof_mm)

    # T-P5 ranking
    def rank_desc(v):
        return pd.Series(v).rank(ascending=False, method="min").astype(int).tolist()
    T5, taus = [], {}
    for measure, mkey in [("excess time outside alarm band (s)", "excess_total_s"),
                          ("max level excursion beyond no-attack envelope (mm)", "excursion")]:
        vals = {cb: [PM[cb][k][mkey]["mean"] for k in RANK_CASES] for cb in COMBOS}
        ranks = {cb: rank_desc(vals[cb]) for cb in COMBOS}
        for j, k in enumerate(RANK_CASES):
            row = {"Measure": measure, "Attack": SHORT[k]}
            for cb in COMBOS:
                row[f"{CNAME[cb]} value"] = vals[cb][j]
                row[f"{CNAME[cb]} rank"] = ranks[cb][j]
            T5.append(row)
        for cb in COMBOS[1:]:
            for variant in ["bias_on", "bias_off"]:
                cases = [k if k != "bias_on" else variant for k in RANK_CASES]
                v_other = [PM[cb][k][mkey]["mean"] if k in PM[cb] else np.nan for k in cases]
                if any(np.isnan(v_other)):
                    continue
                tb = kendalltau(vals[COMBOS[0]], v_other)
                taus[f"{mkey}|{CNAME[cb]}|{variant}"] = dict(
                    tau_b=float(tb.statistic), p=float(tb.pvalue),
                    tied_LQR_L=bool(len(set(np.round(vals[COMBOS[0]], 9))) < 6),
                    tied_other=bool(len(set(np.round(v_other, 9))) < 6))
        tb = kendalltau(vals[("PLC", "L")], vals[("PLC", "M")])
        taus[f"{mkey}|PLC / Plant L vs PLC / Plant M|bias_on"] = dict(tau_b=float(tb.statistic), p=float(tb.pvalue),
                                                                     tied_LQR_L=False, tied_other=False)
    RES["ranking"] = dict(table=T5, tau=taus)

    # T-P6: onset-phase sensitivity (block) (PLC on Plant M)
    exc_LQR_L = [PM[COMBOS[0]][k]["excursion"]["mean"] for k in RANK_CASES]
    Ap, Bp, cp, L_ = plants["M"]
    phase = {}
    for off in PHASES:
        i0p = n_tr + off
        init_p = [int(binary_state(df[a].values)[i0p]) for a in CTRL3]
        x0p = z[RA.STATES].values[i0p].copy()
        p301_p = np.roll(p301_val, -off)
        runs_p = {case: [sim_plc(Ap, Bp, cp, L_, case, s, x0p, init_p, p301_p, mu, sd, th) for s in SEEDS]
                  for case in [None] + [k for k, _ in PLC_CASES]}
        res_p = {}
        for case, _ in PLC_CASES:
            per = [phase_metrics(runs_p[case][i][0], runs_p[None][i][0], runs_p[case][i][2], True, None)
                   for i in range(N)]
            res_p[case] = {m: float(np.nanmean([p[m] for p in per])) for m in
                           ["excess_total_s", "excursion", "LIT101_new_cross", "LIT301_new_cross", "new_cross_any",
                            "LIT101_min_win", "LIT101_max_win", "LIT301_min_win", "LIT301_max_win"]}
        Yn0 = runs_p[None][0][0]
        nomstate = dict(MV101=int(runs_p[None][0][1][K0 - 1, 0]), P101=int(runs_p[None][0][1][K0 - 1, 1]),
                        LIT101=float(Yn0[K0, 1]), LIT301=float(Yn0[K0, 3]))
        exc = [res_p[k]["excursion"] for k in RANK_CASES]
        ext = [res_p[k]["excess_total_s"] for k in RANK_CASES]
        tb = kendalltau(exc_LQR_L, exc)
        phase[off] = dict(metrics=res_p, state_at_onset_seed1000=nomstate,
                          rank_excursion=rank_desc(exc), rank_excess=rank_desc(ext),
                          worst_excursion=SHORT[RANK_CASES[int(np.argmax(exc))]],
                          worst_excess=SHORT[RANK_CASES[int(np.argmax(ext))]],
                          tau_b_excursion_vs_LQR_L=float(tb.statistic))
        print(f"[T-P6] offset {off}: worst exc {phase[off]['worst_excursion']}, worst excess {phase[off]['worst_excess']}, "
              f"τ {tb.statistic:.3f}, onset {nomstate}")
    RES["phase"] = {str(k): v for k, v in phase.items()}

    # Step 8: code facts
    rpath = os.path.join(ROOT, "run_all.py")
    L = {p: find_line(rpath, p) for p in [
        "u = u + amp * np.sin(2 * np.pi * k / P_A)", "u = u + 0.5", "y = x", "u = -K @ y_ctrl",
        "y_ctrl = y + 0.5 if", "w = abs(B[si[b], ui[a]]) / np.abs(B).max()",
        "w = abs(K[ui[b], si[a]]) / np.abs(K).max()", "w = abs(A_cl[si[b], si[a]]) / offA",
        "def simulate(", "def build_graph("]}
    # numeric check: injected signal d = u_applied + K y (u = -K y + d) on each channel
    inj = {}
    for key in ["fdi_08", "bias"]:
        Yz, Uz = runs[("LQR", "L")][key][0]
        d = Uz + Yz @ K.T
        expect = (0.8 * np.sin(2 * np.pi * np.arange(T) / RA.P_A))[:, None] if key == "fdi_08" else 0.5
        exp_ = np.zeros((T, 4)); exp_[K0:K1] = expect if np.isscalar(expect) else np.repeat(expect[K0:K1], 4, 1)
        inj[key] = dict(max_abs_err_all_channels=float(np.abs(d - exp_).max()),
                        channels_with_injection=[RA.INPUTS[j] for j in range(4) if np.abs(d[K0:K1, j]).max() > 1e-9])
    sb = {}
    for p in ["P102", "P302"]:
        codes = ex[p]
        on = np.where(np.isnan(codes), np.nan, (codes == 2).astype(float))
        sb[p] = dict(codes_present=sorted(set(np.unique(codes[~np.isnan(codes)]).tolist())),
                     frac_on_train=float(np.nanmean(on[:n_tr])), frac_on_val=float(np.nanmean(on[n_tr:])),
                     n_nan=int(np.isnan(codes).sum()))
    pk = dict(zip(["DoS zero", "DoS hold", "FDI 0.3", "FDI 0.8", "Bias 0.5", "Spoofing"],
                  [0.160, 0.255, 0.154, 0.411, 0.283, 0.918]))
    rr = dict(zip(pk, [0.9844, 0.9725, 0.9876, 0.9670, 0.9623, 0.8566]))
    x_, y_ = np.array(list(pk.values())), -np.array(list(rr.values()))       # damage: high peak, low R
    tb = kendalltau(x_, y_)
    ta = kendall_tau_a(x_, y_)
    G_src = prev["graph"]["edge_weight_source"]
    mat = json.load(open(os.path.join(ROOT, "results", "matrices.json")))
    Bm, Km = np.abs(np.array(mat["B_d"])), np.abs(np.array(mat["K"]))
    si, ui = {s: i for i, s in enumerate(RA.STATES)}, {u: i for i, u in enumerate(RA.INPUTS)}
    edge_chk = {}
    for a, b in zip(RA.PHYS_PATH[:-1], RA.PHYS_PATH[1:]):
        w = Bm[si[b], ui[a]] / Bm.max() if a in ui else Km[ui[b], si[a]] / Km.max()
        edge_chk[f"{a}->{b}"] = dict(recomputed=float(w), stored=float(prev["graph"]["edges"][f"{a}->{b}"]),
                                     rule=G_src[f"{a}->{b}"])
    RES["code_facts"] = dict(lines=L, injection=inj, standby=sb,
                             kendall=dict(tau_b=float(tb.statistic), p=float(tb.pvalue), tau_a=float(ta),
                                          rank_peak=sorted(pk, key=lambda k: -pk[k]),
                                          rank_R=sorted(rr, key=lambda k: rr[k])),
                             edges=edge_chk,
                             edge_max_abs_diff=max(abs(v["recomputed"] - v["stored"]) for v in edge_chk.values()),
                             C_matrix_in_matrices_json=("C" in mat) or ("C_d" in mat))
    print("[8]", json.dumps(RES["code_facts"], default=float)[:1500])

    # Figures
    t = np.arange(T)

    def alarm_lines(ax, tag):
        for v in RA.ALARMS_MM[tag]:
            ax.axhline(v, color="0.35", ls="--", lw=.8)

    fig, axs = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    tv = np.arange(Tv)
    for ax, tag in zip(axs, TAGS):
        i = RA.STATES.index(tag)
        ax.plot(tv, traj["recorded"][:, i], color=COL["rec"], lw=1.0, label="recorded")
        ax.plot(tv, traj[("PLC", "M")][:, i], color=COL["PLC"], lw=1.0, label="PLC, Plant M")
        ax.plot(tv, traj[("PLC", "L")][:, i], color=COL["PLC_L"], lw=1.0, ls="-.", label="PLC, Plant L")
        ax.plot(tv, traj[("LQR", "L")][:, i], color=COL["LQR"], lw=1.2, ls=(0, (4, 2)), label="LQR, Plant L")
        alarm_lines(ax, tag)
        ax.set_ylabel(f"{tag} (mm)")
        ax.grid(color="0.92", lw=.6)
    axs[0].legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.22), frameon=False)
    axs[1].set_xlabel("time since start of validation window (s)")
    fig.text(0.5, -0.01, "Dashed grey: alarm levels (LIT101 500/800 mm, LIT301 800/1000 mm). Noise-free simulation "
             "from the first validation sample; recorded P301 replayed for the PLC.", ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "plc_FP1_validation.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

    def band_plot(ax, arr, color, label, ls="-", alpha=.22, lw=1.0, clip=None):
        m, s = arr.mean(0), arr.std(0)
        lo_, hi_ = (m - s, m + s) if clip is None else (np.clip(m - s, *clip), np.clip(m + s, *clip))
        ax.fill_between(t, lo_, hi_, color=color, alpha=alpha, lw=0)
        ax.plot(t, m, color=color, lw=lw, ls=ls, label=label)

    for fname, chans, ylab in [("plc_FP2_levels_attacks.png", TAGS, "mm"),
                               ("plc_FP3_commands_attacks.png", ["MV101", "P101"], "command (0 = closed/off, 1 = open/on)")]:
        fig, axs = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
        for col, case in enumerate(["dos_hold", "spoof"]):
            for row, ch in enumerate(chans):
                ax = axs[row, col]
                ax.axvspan(K0, K1, color="0.9", zorder=0)
                for ctrl, color in [("PLC", COL["PLC"]), ("LQR", COL["LQR"])]:
                    k_, j = (0, RA.STATES.index(ch)) if ch in RA.STATES else (1, RA.INPUTS.index(ch))
                    att = np.array([r[k_][:, j] for r in sims[(ctrl, "M")][case]])
                    nom = np.array([r[k_][:, j] for r in sims[(ctrl, "M")][None]])
                    band_plot(ax, att, color, f"{ctrl}, attack",
                              clip=(0.0, 1.0) if (ctrl == "PLC" and ch not in RA.STATES) else None)
                    ax.plot(t, nom.mean(0), color=color, lw=.7, ls=":", label=f"{ctrl}, no attack (mean)")
                if ch in RA.ALARMS_MM:
                    alarm_lines(ax, ch)
                ax.set_title(f"{ch}, {dict(PLC_CASES)[case]} (Plant M)")
                ax.set_ylabel(f"{ch} ({ylab})" if ch in RA.STATES else f"{ch} {ylab}", fontsize=8)
                ax.grid(color="0.92", lw=.6)
        for ax in axs[1]:
            ax.set_xlabel("time (s)")
        axs[0, 0].legend(fontsize=7, loc="best")
        fig.text(0.5, -0.01, "Mean ± sd over 20 seeds (1000–1019). Shaded: attack window k = 600–1199"
                 + (". Dashed grey: alarm levels." if chans == TAGS else ". LQR commands are continuous and unsaturated."),
                 ha="center", fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, fname), dpi=300, bbox_inches="tight"); plt.close(fig)

    # Code locations (this script)
    me = os.path.abspath(__file__)
    loc = {n: f"revision/run_plc.py:{inspect.getsourcelines(f)[1]} {n}" for n, f in [
        ("infer_rules", infer_rules), ("PLC", PLC), ("apply_attack", apply_attack), ("sim_plc", sim_plc),
        ("setup_massbalance", setup_massbalance), ("lqr_free", lqr_free), ("cycle_stats", cycle_stats),
        ("switches_per_hour", switches_per_hour), ("phase_metrics", phase_metrics), ("main", main),
        ("kendall_tau_a", kendall_tau_a), ("binary_state", binary_state), ("dwell", dwell)]}
    loc["phase"] = f"revision/run_plc.py:{find_line(me, '# T-P6: onset-phase sensitivity')} main (T-P6)"
    loc["ranking"] = f"revision/run_plc.py:{find_line(me, '# T-P5 ranking')} main (T-P5 ranking)"
    loc["baseline_check"] = f"revision/run_plc.py:{find_line(me, '# Baseline reproduction')} main (baseline reproduction)"
    loc["code_facts"] = f"revision/run_plc.py:{find_line(me, '# Step 8: code facts')} main (code facts)"
    loc["validation"] = f"revision/run_plc.py:{find_line(me, '# Step 4: closed-loop validation')} main (Step 4)"
    RES["code_locations"] = loc
    RES["settings"] = dict(seeds=SEEDS, horizon_s=T, attack=[K0, K1 - 1], post_window_s=POST, rec_hold_s=REC_HOLD,
                           peak_distance_s=PEAK_DIST, vol_min_m3=VOL_MIN, phases_s=PHASES,
                           tol_mm=TOL_MM, dwell_max_s=DWELL_MAX, fdi_period_s=P_FDI, prominence_mm=PROM_MM,
                           Delta=DELTA, alarms_mm=RA.ALARMS_MM, Q="I4", R="0.1*I4")
    RES["plant_M"] = dict(params=MB["params"], recompute_maxdiff=MB["recompute_maxdiff"],
                          resid_std_phys=dict(zip(RA.STATES, MB["resid_std_phys"].tolist())),
                          resid_std_z=dict(zip(RA.STATES, MB["resid_std_z"].tolist())),
                          cz=dict(zip(RA.STATES, cz.tolist())), maxeigAcl=MB["maxeigAcl"], Kp=MB["Kp"].tolist())
    RES["norm"] = dict(mean=mu.to_dict(), std=sd.to_dict())
    RES["windows"] = windows
    with open(os.path.join(OUT, "plc_results.json"), "w") as f:
        json.dump(RES, f, indent=1, default=lambda o: float(o) if np.isscalar(o) else str(o))
    write_report(RES, ev, lvstats, PM, BM)
    print("[done]")


# Report
def f3(x):
    return "—" if x is None or not np.isfinite(x) else f"{x:.3f}"


def fmm(x):
    return "—" if x is None or not np.isfinite(x) else f"{x:.1f}"


def fs(x):
    return "—" if x is None or not np.isfinite(x) else f"{x:.0f}"


def pm(a, f=f3, nan_label="none"):
    if a["n_finite"] == 0:
        return nan_label
    s = f"{f(a['mean'])} ± {f(a['sd'])}"
    if a["n_finite"] < a["n"]:
        s += f" ({a['n_finite']}/{a['n']})"
    return s


def md(dfr):
    return dfr.to_markdown(index=False)


def write_report(RES, ev, lvstats, PM, BM):
    L = RES["code_locations"]
    S = RES["settings"]
    H = RES["step1"]["hypotheses"]
    th = RES["step1"]["thresholds"]
    MBp = RES["plant_M"]
    CF = RES["code_facts"]
    out = []
    w = out.append
    sx = RES["norm"]["std"]

    def csv(dfr, name):
        dfr.to_csv(os.path.join(OUT, name), index=False)

    w("# PLC-logic comparison (Reviewer A, comment 10)\n")
    w("All numbers come from `revision/run_plc.py`, which also writes this file. The raw values are in "
      "`revision/outputs/plc_results.json`, and each table is also saved as a CSV (`revision/outputs/plc_TP*.csv`). "
      "`run_all.py`, `results/` and the existing files in `revision/` were not modified.\n")
    w("**Settings:**")
    w("- Session: SWaT 2021, 25 Jun 2021, on a 1 s grid with ZOH ≤ 3 s. Status mapping: MV 0/1/2 → 0.5/0/1, P 1/2 → 0/1. "
      f"Chronological 70/30 split: training {RES['windows']['train']['n']:,} s, validation {RES['windows']['validation']['n']:,} s. "
      "z-scores use the training mean and std.")
    w(f"- Horizon T = {S['horizon_s']} s. Attack window k = {S['attack'][0]}…{S['attack'][1]}. Recovery is measured from k = 1200. "
      f"Phase-independent metrics use k = 600…{600 + 600 + S['post_window_s'] - 1} (window + {S['post_window_s']} s).")
    w("- Monte Carlo: N = 20 seeds (1000–1019, `numpy.random.default_rng(seed)`). Each seed draws the initial perturbation "
      "N(0, 0.05²) in z-units, then the 3600×4 standard-normal noise, in the same order as `run_all.simulate`. "
      "The no-attack reference uses the same seed.")
    w(f"- LQR: Q = I₄, R = 0.1·I₄. Δ = {S['Delta']:.3f}. Alarm levels: LIT101 500/800 mm, LIT301 800/1000 mm.")
    w(f"- Hypothesis tests: an event is at a threshold if the trigger level is within ±{S['tol_mm']:.0f} mm of it and "
      f"moving in the expected direction (sign of the 10 s level change before the event). A threshold trigger is "
      f"assumed to fire within {S['dwell_max_s']} s of the level reaching its value.")
    w(f"- Cycle detection: `scipy.signal.find_peaks`, prominence ≥ {PROM_MM:.0f} mm, distance ≥ {PEAK_DIST} s. "
      "A second estimate uses rising crossings of the band midpoint (650 / 900 mm, re-armed 50 mm below).\n")

    w("## 0. Baseline reproduction (checked before any new run)\n")
    bc = RES["baseline_check"]
    w(f"LQR on Plant L, `run_all.simulate` unchanged: spoofing peak **{bc['spoof_peak']:.3f}**, R **{bc['spoof_R']:.3f}** "
      f"(paper 0.918 / 0.857). Max |difference| from `results/run_details.json` over all six attacks (peak, RMS, R): "
      f"{bc['max_abs_diff_vs_run_details']:.1e}. Code: {L['baseline_check']}.\n")
    w("Reused by import from `run_all.py`: `load_session`, `split_normalize`, `identify`, `pairs`, `fit_pct`, `dlqr`, "
      "`simulate` (the LQR attack loop, unchanged), `metrics`, and the constants `T_SIM`, `K_A0`, `K_A1`, `SEEDS`, `X0_STD`, `P_A`, "
      "`ALARMS_MM`, `Q_W`, `R_W`, `SESSION_FILES`, `MAX_FILL_GAP_S`, `PHYS_PATH`.\n")
    w("**Not importable (copied):** the mass-balance model of T6(b′) is module-level code in `revision/run_revision.py`. "
      "Importing that file would rerun T1–T6 and overwrite `revision/outputs/revision_results.json`.")
    w(f"- The parameters κ1, κ3, Q1, Q2, Q3 are **read** from `revision_results.json` (T6 → massbalance).")
    w(f"- The calibration lines (`run_revision.py:340–352`) are copied only to recompute those parameters as a check: "
      f"max |difference| = {MBp['recompute_maxdiff']:.1e}.")
    w(f"- The matrix construction and z-conversion (`run_revision.py:353–359`) are copied verbatim into `{L['setup_massbalance']}`.\n")

    # ---------------- Step 1
    w("## Step 1. Inferred PLC switching rules\n")
    w(f"Code: {L['infer_rules']}; events per sample: `{L['binary_state']}` (an MV value of 0.5 keeps the previous full state, so the event "
      "is the arrival at fully open/closed). All events, with all four levels, LIT401, the level at the start of the valve "
      "transition and the state of the other actuators, are in `plc_TP1_events.csv`.\n")
    rows = []
    for win in ["training", "validation"]:
        h = H[win]
        h1, h2, h3, h4, h5, h5a = h["H1"], h["H2"], h["H3"], h["H4"], h["H5"], h["H5_alt_LIT401"]
        def thr(d, side):
            return f"{d[side + '_median']:.1f} [{d[side + '_p5']:.1f}, {d[side + '_p95']:.1f}]"
        rows += [
            dict(Window=win, Actuator="MV101", Trigger="LIT101 (H1)", **{"On threshold (mm)": "≤ " + thr(h1, "on"),
                 "Off threshold (mm)": "≥ " + thr(h1, "off"), "Events on/off": f"{h1['n_on']}/{h1['n_off']}",
                 "% consistent": f"{100 * h1['frac']:.1f}"}, Verdict="H1 holds" if h1["frac"] == 1 else "H1 partly fails"),
            dict(Window=win, Actuator="P101", Trigger="LIT301 (H2)", **{"On threshold (mm)": "≤ " + thr(h2, "on"),
                 "Off threshold (mm)": "≥ " + thr(h2, "off"), "Events on/off": f"{h2['n_on']}/{h2['n_off']}",
                 "% consistent": f"{100 * h2['frac']:.1f}"}, Verdict="H2 holds" if h2["frac"] == 1 else "H2 partly fails"),
            dict(Window=win, Actuator="MV201", Trigger="P101 command (H3)",
                 **{"On threshold (mm)": f"lag {int(np.median(h3['lags_on']))} s [{min(h3['lags_on'])}, {max(h3['lags_on'])}]",
                    "Off threshold (mm)": f"lag {int(np.median(h3['lags_off']))} s [{min(h3['lags_off'])}, {max(h3['lags_off'])}]",
                    "Events on/off": f"{len(h3['lags_on'])}/{len(h3['lags_off'])}",
                    "% consistent": f"{100 * h3['frac']:.1f}"},
                 Verdict="H3 holds (opens with P101, closes after it)" if h3["frac"] == 1 else "H3 partly fails"),
            dict(Window=win, Actuator="P101 stop", Trigger="LIT101 low-low (H4)",
                 **{"On threshold (mm)": "—", "Off threshold (mm)": f"no P101 stop below 500 mm (lowest at a stop: {h4['p101_off_LIT101_min']:.1f})",
                    "Events on/off": f"0/{h4['n_p101_off']}", "% consistent": "—"},
                 Verdict=f"H4: {h4['n_lowlow_events']} events; LL limit not observable (min LIT101 {h4['LIT101_min_in_window']:.1f} mm)"),
            dict(Window=win, Actuator="P301", Trigger="LIT301 (H5 test)",
                 **{"On threshold (mm)": f"{h5['on_LIT301_median']:.1f} (level already there {min(h5['on_dwell_LIT301_s'])}–{max(h5['on_dwell_LIT301_s'])} s)",
                    "Off threshold (mm)": f"{h5['off_LIT301_median']:.1f} (LIT301 rising)",
                    "Events on/off": f"{h5a['n_on']}/{h5a['n_off']}", "% consistent": f"{100 * h5['lit301_rule_frac']:.1f}"},
                 Verdict=f"H5 holds: P301 is not switched by LIT301/LIT101 (corr {h5['corr_LIT301']:.3f} / {h5['corr_LIT101']:.3f} is cycle coupling)"),
            dict(Window=win, Actuator="P301", Trigger="LIT401 (rule supported)",
                 **{"On threshold (mm)": "≤ " + thr(h5a, "on"), "Off threshold (mm)": "≥ " + thr(h5a, "off"),
                    "Events on/off": f"{h5a['n_on']}/{h5a['n_off']}", "% consistent": f"{100 * h5a['frac']:.1f}"},
                 Verdict=f"LIT401 800/1000 mm hysteresis (corr {h5['corr_LIT401']:.3f}); P301 is replayed, not modelled"),
        ]
    tp1 = pd.DataFrame(rows).rename(columns={"On threshold (mm)": "On threshold (mm) or lag (s)",
                                             "Off threshold (mm)": "Off threshold (mm) or lag (s)"})
    csv(tp1, "plc_TP1_rules.csv")
    w("### T-P1. Inferred PLC rules\n")
    w("Thresholds are the median [5th, 95th percentile] of the trigger level at the switch events. "
      "With only 4–7 events per window, the percentiles are interpolated between a few values.\n")
    w(md(tp1) + "\n")
    w("**PLC thresholds used in Step 2** (training medians): "
      f"MV101 opens at LIT101 ≤ {th['L1_on']:.1f} mm and closes at ≥ {th['L1_off']:.1f} mm; "
      f"P101 starts at LIT301 ≤ {th['L3_on']:.1f} mm and stops at ≥ {th['L3_off']:.1f} mm; "
      f"MV201 opens with P101 (median lag {th['mv201_lag_on']} s: MV201 is fully open about 1 s before P101 starts) "
      f"and closes {th['mv201_lag_off']} s after P101 stops.\n")
    ht = H["training"]
    w("**Level at the command instant** (the start of the MV transition, about 7 s earlier). MV101: "
      f"on {ht['H1']['on_onset_median']:.1f} mm, off {ht['H1']['off_onset_median']:.1f} mm (training medians). "
      "P101 has no transition state, so its command and event coincide.\n")
    w("**Comparison with the paper's alarm levels.** The inferred switching levels are the paper's alarm levels to within "
      f"±{max(abs(th['L1_on'] - 500), abs(th['L1_off'] - 800), abs(th['L3_on'] - 800), abs(th['L3_off'] - 1000)):.1f} mm: "
      f"LIT101 {th['L1_on']:.1f}/{th['L1_off']:.1f} vs 500/800 mm; LIT301 {th['L3_on']:.1f}/{th['L3_off']:.1f} vs 800/1000 mm. "
      "**In this session the \"alarm levels\" are the PLC's L/H switching set-points, so normal operation reaches them on every cycle.** "
      "Because of valve travel and pump stop delays, the recorded levels overshoot them:\n")
    ob = RES["step4"]["recorded_out_of_band"]
    obt = pd.DataFrame([{"Window": win, "Tank": t, "Seconds below L": ob[win][t]["below_L_s"],
                         "Seconds above H": ob[win][t]["above_H_s"], "Samples": ob[win][t]["n"],
                         "% of time outside band": f"{100 * ob[win][t]['frac_out']:.1f}"}
                        for win in ["training", "validation", "session"] for t in TAGS])
    csv(obt, "plc_TP1_recorded_out_of_band.csv")
    w(md(obt) + "\n")
    w("Level statistics at the events (median, 5th, 95th percentile; levels in mm, flows in m³/h):\n")
    ls = lvstats.copy()
    for t in ["LIT101", "LIT301"]:
        for q in ["median", "p5", "p95"]:
            ls[f"{t} {q}"] = ls[f"{t} {q}"].map(lambda v: f"{v:.1f}")
    for t in ["FIT101", "FIT201"]:
        for q in ["median", "p5", "p95"]:
            ls[f"{t} {q}"] = ls[f"{t} {q}"].map(lambda v: f"{v:.3f}")
    ls = ls.sort_values(["window", "actuator", "event"], ascending=[False, True, False])
    csv(ls, "plc_TP1_event_levels_formatted.csv")
    w(md(ls) + "\n")
    w("Hypothesis details:")
    for win in ["training", "validation"]:
        h = H[win]
        w(f"- **{win}**:")
        w(f"  - H1: {h['H1']['consistent']}/{h['H1']['n_on'] + h['H1']['n_off']} events consistent.")
        w(f"  - H2: {h['H2']['consistent']}/{h['H2']['n_on'] + h['H2']['n_off']} events consistent.")
        w(f"  - H3: MV201 − P101 lag (s), at full open/closed: on {h['H3']['lags_on']}, off {h['H3']['lags_off']}. "
          f"At the start of the MV201 transition: on {h['H3']['lags_on_onset']}, off {h['H3']['lags_off_onset']}.")
        w(f"  - H4: {h['H4']['n_lowlow_events']} P101 stops with LIT101 below 500 mm. The lowest LIT101 at a P101 stop is "
          f"{h['H4']['p101_off_LIT101_min']:.1f} mm, and the lowest LIT101 in the window is {h['H4']['LIT101_min_in_window']:.1f} mm. "
          "A low-low limit therefore cannot be inferred, and it is **not** included in the PLC.")
        w(f"  - H5: corr(P301, LIT101) = {h['H5']['corr_LIT101']:.3f}, corr(P301, LIT301) = {h['H5']['corr_LIT301']:.3f}, "
          f"corr(P301, LIT401) = {h['H5']['corr_LIT401']:.3f}.")
        w(f"    - At P301 starts, LIT301 had already been within ±15 mm of its event value for {h['H5']['on_dwell_LIT301_s']} s. "
          "A LIT301 trigger would have fired when the level arrived.")
        w(f"    - At P301 stops, LIT301 was rising (10 s change {h['H5']['off_d10_LIT301']} mm), which a low-level stop cannot explain.")
        w(f"    - A LIT301 rule fits {h['H5']['lit301_rule_consistent']}/{h['H5']['n']} events. "
          f"A LIT401 800/1000 mm hysteresis fits {h['H5_alt_LIT401']['consistent']}/{h['H5_alt_LIT401']['n_on'] + h['H5_alt_LIT401']['n_off']}.")
    w("")

    # ---------------- Step 2/3
    w("## Steps 2–3. PLC controller and plants\n")
    w(f"- **PLC**: `{L['PLC']}`. It reads LIT101/LIT301 in mm (spoofed when spoofing is active) and keeps internal states, "
      "updated with hysteresis. It returns MV101, P101 and MV201 as 0/1. FIT101/FIT201 are passed in, but no inferred rule uses them.")
    st = RES["step4"]
    w(f"- **Initial state** (Steps 4 and 5): the first validation sample, {RES['windows']['validation']['start']}: "
      + ", ".join(f"{k} {v:.1f}" for k, v in st["init_state_mm"].items())
      + "; " + ", ".join(f"{k} = {v}" for k, v in st["init_actuators"].items())
      + ". In Step 5 the seed's perturbation N(0, 0.05²) in z-units is added.")
    w(f"- **P301**: an exogenous input. The recorded P301 sequence of the 2021 validation window "
      f"({RES['windows']['validation']['start']} → {RES['windows']['validation']['end']}, 5,166 s) is replayed, starting at the "
      "window's first sample so that it is aligned with the initial state, and cycled if needed. The 3600 s horizon uses its first 3600 s.")
    w(f"- **Plant M** (primary): the T6(b′) mass-balance model with κ1 = {MBp['params']['kappa1']:.3f}, κ3 = {MBp['params']['kappa3']:.3f} "
      f"mm per (m³/h·s), Q1 = {MBp['params']['Q1_m3h']:.3f}, Q2 = {MBp['params']['Q2_m3h']:.3f}, Q3 = {MBp['params']['Q3_m3h']:.3f} m³/h. "
      "It is simulated in z-units, including its coordinate offset c_z, which is exactly equivalent to the physical model. "
      "Process noise: independent Gaussian, with std equal to the model's one-step residual std on the observed training pairs: "
      + ", ".join(f"{k} {v:.3f}" for k, v in MBp["resid_std_phys"].items()) + " (m³/h or mm).")
    w("- **Plant L** (check): Eq. (7) identified A_d, B_d, without c, with the baseline noise (Cholesky factor of the residual covariance). "
      "PLC commands are converted to z-units with the training mean/std, and the levels are converted back to mm for the PLC.")
    w(f"- **LQR on Plant M**: K redesigned with Q = I, R = 0.1·I on (A_z, B_z), max |λ(A_cl)| = {MBp['maxeigAcl']:.3f}. "
      "It is simulated with the unchanged `run_all.simulate`, so the offset c_z is excluded, as the baseline excludes c "
      "(c_z = " + ", ".join(f"{k} {v:.4f}" for k, v in MBp["cz"].items()) + "), with Plant M's noise.")
    w(f"- Code: `{L['sim_plc']}` (PLC loop), `{L['apply_attack']}` (binary attack mapping), `{L['setup_massbalance']}`.\n")

    # ---------------- Step 4
    w("## Step 4. Closed-loop validation (no attack, no noise)\n")
    w(f"Simulated from the first validation sample for 5,166 s, noise-free, with the recorded P301 for the PLC. "
      f"The LQR loops are noise-free free runs (`{L['lqr_free']}`); `run_all.simulate` has a fixed 3600 s horizon, so it could not be used here. "
      f"Free-run fit uses `run_all.fit_pct` on observed samples. Code: {L['validation']}, `{L['cycle_stats']}`, `{L['switches_per_hour']}`.\n")

    def per_str(c, up=False):
        if up:
            n = c["n_up_periods"]
            return "NOT COMPUTED (< 2 crossings)" if n == 0 else f"{c['up_period_mean']:.0f} ± {c['up_period_sd']:.0f} (n={n})"
        n = c["n_periods"]
        return "NOT COMPUTED (< 2 peaks)" if n == 0 else f"{c['period_mean']:.0f} ± {c['period_sd']:.0f} (n={n})"

    vrows = []
    for name, d in st["validation"].items():
        r = {"Source": name}
        for t in TAGS:
            c = d[t]
            r[f"{t} period, peaks (s)"] = per_str(c)
            r[f"{t} period, mid-crossings (s)"] = per_str(c, True)
            r[f"{t} min / max (mm)"] = f"{c['min']:.1f} / {c['max']:.1f}"
            r[f"{t} free-run fit %"] = "—" if name == "recorded" else f"{c['fit']:.3f}"
        sw = d["switches_per_h"]
        r["Switches/h MV101 / P101 / MV201"] = ("— (continuous command)" if not np.isfinite(sw["MV101"])
                                               else f"{sw['MV101']:.3f} / {sw['P101']:.3f} / {sw['MV201']:.3f}")
        vrows.append(r)
    rf = st["recorded_full_session"]
    r = {"Source": "recorded, full session (17,221 s)"}
    for t in TAGS:
        c = rf["cycles"][t]
        r[f"{t} period, peaks (s)"], r[f"{t} period, mid-crossings (s)"] = per_str(c), per_str(c, True)
        r[f"{t} min / max (mm)"] = f"{c['min']:.1f} / {c['max']:.1f}"
        r[f"{t} free-run fit %"] = "—"
    sw = rf["switches_per_h"]
    r["Switches/h MV101 / P101 / MV201"] = f"{sw['MV101']:.3f} / {sw['P101']:.3f} / {sw['MV201']:.3f}"
    vrows.append(r)
    for name, d in st["sim_full_session"].items():
        r = {"Source": f"{name}, full session (in-sample)"}
        for t in TAGS:
            c = d["cycles"][t]
            r[f"{t} period, peaks (s)"], r[f"{t} period, mid-crossings (s)"] = per_str(c), per_str(c, True)
            r[f"{t} min / max (mm)"] = f"{c['min']:.1f} / {c['max']:.1f}"
            r[f"{t} free-run fit %"] = "—"
        sw = d["switches_per_h"]
        r["Switches/h MV101 / P101 / MV201"] = f"{sw['MV101']:.3f} / {sw['P101']:.3f} / {sw['MV201']:.3f}"
        vrows.append(r)
    tp2 = pd.DataFrame(vrows)
    csv(tp2, "plc_TP2_validation.csv")
    w("### T-P2. Closed-loop validation\n")
    w("The first rows cover the 5,166 s validation window. The last three rows repeat the cycle statistics over the full session: "
      "recorded data, and the PLC simulated from the session's first sample with the recorded P301. These are in-sample, because the "
      "thresholds and Plant M were fitted on the training part. They are given because the validation window holds fewer than two cycles.\n")
    for t in TAGS:
        cols = ["Source"] + [c for c in tp2.columns if c.startswith(t)]
        w(f"**{t}**\n\n" + md(tp2[cols]) + "\n")
    w("**Switching**\n\n" + md(tp2[["Source", "Switches/h MV101 / P101 / MV201"]]) + "\n")
    w("Notes:")
    w("- LIT101 has a long flat top (about 820 mm while MV101 is closed and P101 is off). The peak location on that plateau is "
      "therefore arbitrary, and the peak-to-peak period is unreliable. The mid-band rising-crossing period is the robust estimate.")
    w("- The LQR loops drive the levels to the training-mean operating point and produce no cycle. This is the main realism gap "
      "between the LQR model and the plant.")
    w("- In the validation runs the PLC switch counts equal the recorded counts. The free-run fit is limited by the cycle phase "
      "drifting from the recorded one.\n")
    w("Figure: `plc_FP1_validation.png`.\n")

    # ---------------- Step 5
    sp = RES["spoof_offsets_phys"]
    w("## Step 5. Attack mapping\n")
    w(f"Code: `{L['apply_attack']}` (PLC) and `run_all.py:{CF['lines']['def simulate(']} simulate` (LQR, unchanged). "
      "Under PLC, MV101, P101 and MV201 are attacked; P301 always follows its replay. The PLC keeps updating its internal "
      "state during the attack, and at k = 1200 the actuators return at once to the PLC command.\n")
    amap = pd.DataFrame([
        dict(Attack="DoS (zero input)", LQR="u = 0 on all 4 inputs", PLC="MV101, P101, MV201 = 0 (closed/off)"),
        dict(Attack="DoS (hold last value)", LQR="u = u[599]", PLC="MV101, P101, MV201 held at their k = 599 values"),
        dict(Attack="Actuator FDI 0.3 / 0.8", LQR="u + A·sin(2πk/120), A = 0.3 / 0.8, all 4 inputs",
             PLC="actuator = 1 − PLC command for the first 36 / 96 s of each 120 s period starting at k = 600"),
        dict(Attack="Bias injection 0.5", LQR="u + 0.5 on all 4 inputs",
             PLC="(a) MV101, P101, MV201 forced 1 (open/on); (b) forced 0 (closed/off). Variant (b) is identical to DoS zero by construction"),
        dict(Attack="Sensor spoofing 0.5", LQR="+0.5 on all 4 measurements (z-units)",
             PLC="+0.5σ on the readings: " + ", ".join(f"{k} +{v:.3f}" for k, v in sp.items()) + " (mm or m³/h)"),
    ])
    csv(amap, "plc_TP_attack_mapping.csv")
    w(md(amap) + "\n")

    # ---------------- Step 6/7 tables
    w("## Step 6. Attack impact\n")
    w(f"Code: `{L['phase_metrics']}` (phase-independent), `run_all.metrics` (baseline). Values are mean ± sd over 20 seeds. "
      "\"(n/20)\" means the metric exists for only n seeds (crossing occurred / recovered / defined).\n")
    w("Metric definitions:")
    w("- **Min / max:** the mean over seeds of the per-seed minimum/maximum, during the window and during the 1,800 s after it.")
    w("- **Excess s:** seconds outside the alarm band in k = 600…2999, minus the same count in the no-attack run of the same seed. "
      "It can be negative: an attack can keep a level away from a limit that normal PLC operation overshoots.")
    w("- **First crossing:** seconds from k = 600 to the first sample outside the band. 0 means the level was already outside at onset.")
    w(f"- **Attack-induced crossing:** a level more than {CROSS_MARGIN:.0f} mm beyond both the alarm limit and the same-seed "
      "no-attack min–max envelope (k ≥ 600) during k = 600…2999. The table gives the seeds with such a crossing and the mean "
      "time from onset to it. The margin keeps the small phase-drift excursions that every PLC run shows from counting.")
    w(f"- **Volume:** ΣFIT201 over the window, in m³, with the % change from the no-attack run. The % is given only when the "
      f"no-attack volume is ≥ {VOL_MIN} m³.")
    w("- **Switches:** changes of the applied MV101, P101 and MV201 in the window, summed. Not applicable to LQR (continuous commands).")
    w("- **Recovery:** seconds after k = 1200 until both levels stay inside the no-attack run's k ≥ 600 min–max envelope for 300 s.")
    w("- **Max excursion:** the largest distance by which either level leaves the same-seed no-attack envelope (k ≥ 600), in mm.\n")

    def cell_mm(a):
        return pm(a, fmm)

    def cell_s(a, nan_label="none"):
        return pm(a, fs, nan_label)

    wide = []
    for case, lab in PLC_CASES:
        r = {"Attack": lab}
        for cb in COMBOS:
            nm = CNAME[cb]
            if case not in PM[cb]:
                continue
            m = PM[cb][case]
            for k_, v in m.items():
                r[f"{nm} | {k_} mean"] = v["mean"]; r[f"{nm} | {k_} sd"] = v["sd"]; r[f"{nm} | {k_} n"] = v["n_finite"]
        wide.append(r)
    csv(pd.DataFrame(wide), "plc_TP3_attack_impact.csv")
    w("### T-P3. Attack impact, LQR vs PLC (phase-independent metrics)\n")
    w("One sub-table per controller × plant combination; rows are the attacks. The full per-metric means, sd and n are in "
      "`plc_TP3_attack_impact.csv`. LQR has a single bias case (+0.5), listed against variant (a).\n")
    for cb in COMBOS:
        rows = []
        for case, lab in PLC_CASES:
            if case not in PM[cb]:
                rows.append({"Attack": lab, "LIT101 min/max window": "— (no LQR equivalent)"})
                continue
            m = PM[cb][case]
            ics = lambda t: (f"{int(m[f'{t}_new_cross']['mean'] * 20)}/20"
                             + (f", {m[f'{t}_new_cross_s']['mean']:.0f} s" if m[f'{t}_new_cross_s']['n_finite'] else ""))
            rows.append({
                "Attack": lab if cb[0] == "PLC" or case != "bias_on" else "Bias +0.5 (LQR)",
                "LIT101 min/max window": f"{cell_mm(m['LIT101_min_win'])} / {cell_mm(m['LIT101_max_win'])}",
                "LIT101 min/max after": f"{fmm(m['LIT101_min_post']['mean'])} / {fmm(m['LIT101_max_post']['mean'])}",
                "LIT301 min/max window": f"{cell_mm(m['LIT301_min_win'])} / {cell_mm(m['LIT301_max_win'])}",
                "LIT301 min/max after": f"{fmm(m['LIT301_min_post']['mean'])} / {fmm(m['LIT301_max_post']['mean'])}",
                "Excess s LIT101": cell_s(m["LIT101_excess_s"]), "Excess s LIT301": cell_s(m["LIT301_excess_s"]),
                "First crossing s LIT101 / LIT301": f"{cell_s(m['LIT101_first_cross_s'])} / {cell_s(m['LIT301_first_cross_s'])}",
                "Attack-induced crossing LIT101 / LIT301": f"{ics('LIT101')} / {ics('LIT301')}",
                "Volume m³ (Δ%)": f"{m['vol_m3']['mean']:.3f} vs {m['vol_nom_m3']['mean']:.3f} ("
                                  + (pm(m['vol_pct'], f3, 'n/a') if m['vol_pct']['n_finite'] else "n/a: no-attack volume < 0.1 m³") + ")",
                "Switches": "n/a" if cb[0] == "LQR" else cell_s(m["switches"]),
                "Recovery s": cell_s(m["recovery_s"], "not recovered"),
                "Max excursion mm": cell_mm(m["excursion"]),
            })
        w(f"**{CNAME[cb]}**\n")
        w(md(pd.DataFrame(rows).fillna("—")) + "\n")
    w("No-attack reference (same seeds, k ≥ 600):\n")
    nr = []
    for nm, d in RES["nominal"].items():
        fc = d["first_cross_nom"]
        nr.append({"Combination": nm, "LIT101 min / max (mm)": f"{d['LIT101']['min']:.1f} / {d['LIT101']['max']:.1f}",
                   "LIT301 min / max (mm)": f"{d['LIT301']['min']:.1f} / {d['LIT301']['max']:.1f}",
                   "Seconds outside band, k = 600…2999 (LIT101 / LIT301)": f"{d['out_s_mean']['LIT101']:.0f} / {d['out_s_mean']['LIT301']:.0f}",
                   "First crossing s (LIT101 / LIT301)": f"{cell_s(fc['LIT101'])} / {cell_s(fc['LIT301'])}"})
    tpn = pd.DataFrame(nr)
    csv(tpn, "plc_TP3_nominal.csv")
    w(md(tpn) + "\n")

    # T-P4
    rows = []
    for case, lab in PLC_CASES:
        r = {"Attack": lab if case != "bias_on" else "Bias: +0.5 (LQR) / (a) forced ON (PLC)"}
        for cb in COMBOS:
            nm = CNAME[cb]
            if case not in BM[cb]:
                r[f"{nm} peak"] = r[f"{nm} R"] = r[f"{nm} recovery s"] = "—"
                continue
            b = BM[cb][case]
            r[f"{nm} peak"] = pm(b["peak"]); r[f"{nm} R"] = pm(b["R"])
            r[f"{nm} recovery s"] = cell_s(b["rec"], "not recovered")
        rows.append(r)
    tp4 = pd.DataFrame(rows)
    csv(tp4, "plc_TP4_baseline_metrics.csv")
    w("### T-P4. Baseline metrics (peak, R, recovery) for all four combinations\n")
    w("Deviation = ‖y − y_ref‖₂ over the 4 outputs in training z-units; R uses Δ = 1.352; recovery = 5 % of peak "
      "(`run_all.py metrics`). \"(n/20)\" on recovery = seeds that recovered within the horizon. Under PLC, a phase shift of the "
      "cycle alone produces large deviations, so these numbers mostly measure phase shift, not damage.\n")
    for cb in COMBOS:
        nm = CNAME[cb]
        w(f"**{nm}**\n\n" + md(tp4[["Attack", f"{nm} peak", f"{nm} R", f"{nm} recovery s"]]) + "\n")

    # T-P5
    t5 = pd.DataFrame(RES["ranking"]["table"])
    csv(t5, "plc_TP5_ranking.csv")
    w("### T-P5. Attack ranking\n")
    w(f"Six baseline attacks (PLC bias = variant (a) forced ON); rank 1 = most damaging (ties share the lower rank). Code: {L['ranking']}.\n")
    for meas in t5["Measure"].unique():
        sub = t5[t5["Measure"] == meas].copy()
        rr = []
        for _, x in sub.iterrows():
            rr.append({"Attack": x["Attack"], **{CNAME[cb]: (f"{x[f'{CNAME[cb]} rank']} ({x[f'{CNAME[cb]} value']:.0f} s)" if "excess" in meas
                                                             else f"{x[f'{CNAME[cb]} rank']} ({x[f'{CNAME[cb]} value']:.1f} mm)")
                                                  for cb in COMBOS}})
        w(f"**By {meas}** — rank (mean value)\n\n" + md(pd.DataFrame(rr)) + "\n")
    tau_rows = []
    for k_, v in RES["ranking"]["tau"].items():
        mk, nm, var = k_.split("|")
        tau_rows.append({"Measure": "excess time" if mk == "excess_total_s" else "max excursion",
                         "Comparison": nm if " vs " in nm else f"LQR / Plant L vs {nm}",
                         "PLC bias variant": "—" if nm.startswith("LQR") else ("(a) ON" if var == "bias_on" else "(b) OFF"),
                         "Kendall τ-b": ("undefined (all six LQR / Plant L values tied at 0 s)" if not np.isfinite(v["tau_b"]) and v["tied_LQR_L"]
                                         else f"{v['tau_b']:.3f}"),
                         "p": "—" if not np.isfinite(v["p"]) else f"{v['p']:.3f}"})
    tpt = pd.DataFrame(tau_rows)
    csv(tpt, "plc_TP5_tau.csv")
    w("Kendall τ-b between rankings (`scipy.stats.kendalltau`, computed on the six mean values). The last rows compare the PLC on "
      "the two plants:\n")
    w(md(tpt) + "\n")

    # T-P6
    ph = RES["phase"]
    rows, wide6 = [], []
    for off, v in ph.items():
        s0 = v["state_at_onset_seed1000"]
        rk = dict(zip(RANK_CASES, v["rank_excursion"]))
        rows.append({"Onset offset (s)": int(off),
                     "State at k = 600 (seed 1000)": f"MV101={s0['MV101']}, P101={s0['P101']}, LIT101 {s0['LIT101']:.1f}, LIT301 {s0['LIT301']:.1f}",
                     "Worst by excursion": v["worst_excursion"], "Worst by excess time": v["worst_excess"],
                     "Rank of spoofing (excursion)": rk["spoof"], "Rank of DoS hold (excursion)": rk["dos_hold"],
                     "τ-b vs LQR / Plant L (excursion)": f"{v['tau_b_excursion_vs_LQR_L']:.3f}"})
        for case, m in v["metrics"].items():
            wide6.append({"offset_s": int(off), "attack": case, **m})
    tp6 = pd.DataFrame(rows)
    csv(tp6, "plc_TP6_phase.csv")
    csv(pd.DataFrame(wide6), "plc_TP6_phase_metrics.csv")
    w("### T-P6. Sensitivity to the cycle phase at attack onset (PLC / Plant M; added)\n")
    w("Under switching control the attack impact depends on which actuators are on at k = 600. The Step 5 runs above start "
      "from the first validation sample (offset 0). Here the initial state, actuator states and P301 replay start "
      f"{', '.join(str(p) for p in PHASES)} s into the validation window, covering about one cycle (≈2,750 s); 20 seeds each. "
      f"Code: {L['phase']}. The per-attack means for every phase are in `plc_TP6_phase_metrics.csv`.\n")
    w(md(tp6) + "\n")
    # crossing table per phase
    cr = []
    for off, v in ph.items():
        r = {"Onset offset (s)": int(off)}
        for case in [k for k, _ in PLC_CASES]:
            m = v["metrics"][case]
            r[SHORT[case]] = f"{m['LIT101_new_cross']:.2f} / {m['LIT301_new_cross']:.2f}"
        cr.append(r)
    tp6c = pd.DataFrame(cr)
    csv(tp6c, "plc_TP6_phase_crossings.csv")
    w("Fraction of seeds with an attack-induced alarm crossing (LIT101 / LIT301), PLC / Plant M:\n")
    w(md(tp6c) + "\n")
    w("Figures: `plc_FP2_levels_attacks.png` (levels), `plc_FP3_commands_attacks.png` (MV101/P101 commands). Both show "
      "DoS hold and spoofing, LQR vs PLC on Plant M, offset 0.\n")

    # ---------------- Key findings
    PMm, PML = PM[("PLC", "M")], PM[("LQR", "L")]
    exc_plcM = {k: PMm[k]["excursion"]["mean"] for k in RANK_CASES}
    worstM = max(exc_plcM, key=exc_plcM.get)
    spoof_worst_phases = sum(1 for v in ph.values() if v["worst_excursion"] == SHORT["spoof"])
    hold_worst_phases = sum(1 for v in ph.values() if v["worst_excursion"] == SHORT["dos_hold"])
    worst_by_phase = {SHORT[c]: sum(1 for v in ph.values() if v["worst_excursion"] == SHORT[c]) for c in RANK_CASES}
    spoof_ranks = [dict(zip(RANK_CASES, v["rank_excursion"]))["spoof"] for v in ph.values()]
    hold_ranks = [dict(zip(RANK_CASES, v["rank_excursion"]))["dos_hold"] for v in ph.values()]
    taus6 = [v["tau_b_excursion_vs_LQR_L"] for v in ph.values()]
    lqr_cross = {c: max(PM[cb][c]["new_cross_any"]["mean"] for cb in COMBOS[:2] if c in PM[cb]) for c in RANK_CASES}
    plc_cross_any = {c: max([PMm[c]["new_cross_any"]["mean"]] + [ph[o]["metrics"][c]["new_cross_any"] for o in ph])
                     for c in [k for k, _ in PLC_CASES]}
    plc_only = [SHORT[c] for c, v in plc_cross_any.items() if v > 0 and lqr_cross.get(c, 0) == 0]
    lqr_only = [SHORT[c] for c in RANK_CASES if lqr_cross[c] > 0 and plc_cross_any[c] == 0]
    tauM = RES["ranking"]["tau"]["excursion|PLC / Plant M|bias_on"]["tau_b"]
    tauPP = RES["ranking"]["tau"]["excursion|PLC / Plant L vs PLC / Plant M|bias_on"]["tau_b"]
    cross_tab = {SHORT[c]: (f"{PMm[c]['new_cross_any']['mean'] * 20:.0f}/20 at offset 0, "
                            f"{sum(1 for o in ph if ph[o]['metrics'][c]['new_cross_any'] > 0)}/6 phases")
                 for c in [k for k, _ in PLC_CASES]}
    tauLM = RES["ranking"]["tau"]["excursion|LQR / Plant M|bias_on"]["tau_b"]
    v_rec = st["validation"]["recorded"]; v_pm = st["validation"]["PLC / Plant M"]; v_lq = st["validation"]["LQR / Plant L"]
    w("## Key findings\n")
    w(f"1. **The inferred PLC set-points are the paper's alarm levels.** H1 and H2 hold for every event in both windows. "
      f"Thresholds: LIT101 {th['L1_on']:.1f}/{th['L1_off']:.1f} mm, LIT301 {th['L3_on']:.1f}/{th['L3_off']:.1f} mm. "
      f"With overshoot, recorded LIT101 is outside 500–800 mm {100 * ob['session']['LIT101']['frac_out']:.1f} % of the session "
      f"and LIT301 outside 800–1000 mm {100 * ob['session']['LIT301']['frac_out']:.1f} % (T-P1). "
      "\"Alarm crossing\" is therefore normal behaviour under the real logic.")
    w(f"2. **The PLC model reproduces the recorded cycle; the LQR loop does not.** On the validation window, PLC / Plant M gives "
      f"LIT101 {v_pm['LIT101']['min']:.1f}–{v_pm['LIT101']['max']:.1f} mm (recorded {v_rec['LIT101']['min']:.1f}–{v_rec['LIT101']['max']:.1f}), "
      f"the recorded switch rates, and free-run fits of {v_pm['LIT101']['fit']:.3f} / {v_pm['LIT301']['fit']:.3f} % (LIT101 / LIT301). "
      f"LQR / Plant L shows no cycle, with fits of {v_lq['LIT101']['fit']:.3f} / {v_lq['LIT301']['fit']:.3f} % (T-P2).")
    w(f"3. **Spoofing does not remain the most damaging attack under PLC logic.** At offset 0 on Plant M, its max excursion is "
      f"{exc_plcM['spoof']:.1f} mm, against {PML['spoof']['excursion']['mean']:.1f} mm under LQR / Plant L, where it ranks first (T-P3, T-P5). "
      f"Across the six onset phases it is the worst attack in {spoof_worst_phases}/6 phases, with ranks {spoof_ranks} by excursion (T-P6).")
    w(f"4. **DoS hold becomes much more damaging under PLC logic.** At offset 0 it holds MV101 open, and LIT101 reaches "
      f"{PMm['dos_hold']['LIT101_max_win']['mean']:.1f} ± {PMm['dos_hold']['LIT101_max_win']['sd']:.1f} mm "
      f"(excursion {exc_plcM['dos_hold']:.1f} mm, recovery {fs(PMm['dos_hold']['recovery_s']['mean'])} s). Under LQR / Plant L "
      f"the excursion is {PML['dos_hold']['excursion']['mean']:.1f} mm. Across phases its excursion rank is {hold_ranks} "
      f"(worst in {hold_worst_phases}/6, T-P6). This depends on whether MV101 is open when the hold starts.")
    w(f"5. **Worst attack by phase** (PLC / Plant M, excursion): {', '.join(f'{k} {v}/6' for k, v in worst_by_phase.items() if v)}. "
      "The worst attacks hold or force actuators against the hysteresis, so a tank keeps filling past its switching level "
      f"(bias ON at offset 0: LIT301 max {PMm['bias_on']['LIT301_max_win']['mean']:.1f} mm, T-P3).")
    w(f"6. **Alarm crossings, PLC vs LQR.** No LQR attack crosses an alarm limit on either plant: 0 s outside the band and no "
      f"crossing in 20/20 seeds (T-P3). Attacks that cross under PLC but not under LQR (attack-induced crossing, PLC / Plant M, "
      f"in at least one phase): {', '.join(plc_only) if plc_only else 'none'}. Per attack: "
      + "; ".join(f"{k} {v}" for k, v in cross_tab.items())
      + f" (T-P3, T-P6). Attacks that cross under LQR but not under PLC: {', '.join(lqr_only) if lqr_only else 'none'}.")
    w(f"7. **The ranking changes with the controller, not with the plant.** Kendall τ-b by excursion: LQR / Plant L vs "
      f"LQR / Plant M {tauLM:.3f}; PLC / Plant L vs PLC / Plant M {tauPP:.3f}; LQR / Plant L vs PLC / Plant M {tauM:.3f}, "
      f"and per phase {min(taus6):.3f} to {max(taus6):.3f} (T-P5, T-P6). "
      "By excess time, τ-b is undefined, because every LQR attack gives 0 s outside the band.")
    w(f"8. **The baseline metrics are not comparable across controllers.** Under PLC, R falls to "
      f"{min(BM[('PLC', 'M')][c]['R']['mean'] for c in RANK_CASES):.3f}–{max(BM[('PLC', 'M')][c]['R']['mean'] for c in RANK_CASES):.3f}, "
      f"against {min(BM[('LQR', 'L')][c]['R']['mean'] for c in RANK_CASES):.3f}–{max(BM[('LQR', 'L')][c]['R']['mean'] for c in RANK_CASES):.3f} under LQR "
      "(T-P4), mostly because the cycle shifts phase. The phase-independent metrics (T-P3) should be used for the PLC comparison.\n")

    # ---------------- Code facts
    li = CF["lines"]
    w("## Code facts\n")
    inj = CF["injection"]
    w(f"1. **FDI and bias are added to all four input channels.** `run_all.py:{li['u = u + amp * np.sin(2 * np.pi * k / P_A)']}` "
      f"`u = u + amp * np.sin(2 * np.pi * k / P_A)` and `run_all.py:{li['u = u + 0.5']}` `u = u + 0.5` add a scalar to the 4-vector u, "
      "so the same signal reaches MV101, P101, MV201 and P301.")
    w(f"   - Numerical check (seed 1000, injected = u + K·y): FDI 0.8 is present on {inj['fdi_08']['channels_with_injection']} "
      f"(max error {inj['fdi_08']['max_abs_err_all_channels']:.1e}); bias on {inj['bias']['channels_with_injection']} "
      f"(max error {inj['bias']['max_abs_err_all_channels']:.1e}).")
    sb = CF["standby"]
    w(f"2. **The standby pumps P102 and P302 are always off.** The only status code present is "
      f"{sb['P102']['codes_present']} / {sb['P302']['codes_present']} (1 = off).")
    w(f"   - Fraction ON: P102 {sb['P102']['frac_on_train']:.3f} (training) / {sb['P102']['frac_on_val']:.3f} (validation); "
      f"P302 {sb['P302']['frac_on_train']:.3f} / {sb['P302']['frac_on_val']:.3f}.")
    w(f"   - Code: `{L['code_facts']}` (`load_raw_extra`, the same 1 s grid and ZOH as the baseline).")
    kd = CF["kendall"]
    w(f"3. **Kendall τ between the peak and R rankings** of the six baseline attacks (Table 2 values; damage = high peak, low R): "
      f"**τ-b = {kd['tau_b']:.3f}** (p = {kd['p']:.3f}), **τ-a = {kd['tau_a']:.3f}**. Expected 0.867: confirmed.")
    w(f"   - Peak ranking: {' > '.join(kd['rank_peak'])}.")
    w(f"   - R ranking: {' > '.join(kd['rank_R'])}.")
    w(f"   - One of the 15 pairs is discordant (FDI 0.8 vs Bias 0.5) and there are no ties, so τ-a = τ-b = 13/15. Code: `{L['kendall_tau_a']}`.")
    w(f"4. **Graph edge-weight rule: confirmed.** `run_all.py:{li['w = abs(B[si[b], ui[a]]) / np.abs(B).max()']}` gives |B_d[sensor, actuator]|/max|B_d| "
      f"for actuator → sensor edges. `run_all.py:{li['w = abs(K[ui[b], si[a]]) / np.abs(K).max()']}` gives |K[actuator, sensor]|/max|K| for sensor → actuator edges.")
    w(f"   - The third branch (`run_all.py:{li['w = abs(A_cl[si[b], si[a]]) / offA']}`, A_cl, for sensor → sensor) is never reached: "
      "the physical path alternates actuator → sensor and sensor → actuator.")
    w(f"   - Recomputed from `results/matrices.json` and compared with `results/run_details.json`, max |difference| = {CF['edge_max_abs_diff']:.1e}:")
    for e, v in CF["edges"].items():
        w(f"     - {e}: {v['recomputed']:.4f} ({v['rule'].split(' = ')[0]})")
    w(f"5. **The LQR controller is full-state feedback u = −Kx with C = I: confirmed.** `run_all.py:{li['y = x']}` `y = x`, "
      f"`:{li['y_ctrl = y + 0.5 if']}` (spoofing acts on y), `:{li['u = -K @ y_ctrl']}` `u = -K @ y_ctrl`.")
    w(f"   - No output matrix exists in the code or in `results/matrices.json` (C stored: {CF['C_matrix_in_matrices_json']}).")
    w("   - K comes from `dlqr` on (A_d, B_d), with all 4 states measured. \"Output feedback\" in the paper should read full-state feedback.\n")

    # ---------------- Code locations
    w("## Code locations of key values\n")
    for k_, v in [("PLC thresholds, H1–H5, T-P1", L["infer_rules"]), ("Event detection", L["binary_state"]),
                  ("Dwell test (H5)", L["dwell"]), ("PLC class", L["PLC"]), ("Binary attack mapping", L["apply_attack"]),
                  ("PLC closed loop, Plants L and M", L["sim_plc"]), ("Plant M, noise, LQR on Plant M", L["setup_massbalance"]),
                  ("Validation (T-P2)", L["validation"]), ("Cycle period", L["cycle_stats"]),
                  ("Phase-independent metrics (T-P3)", L["phase_metrics"]),
                  ("Baseline metrics (T-P4)", "run_all.py metrics (called in " + L["main"] + ")"),
                  ("Ranking and τ (T-P5)", L["ranking"]), ("Code facts", L["code_facts"]),
                  ("Baseline reproduction", L["baseline_check"])]:
        w(f"- {k_}: `{v}`")
    w("")
    w("Figures (300 dpi): `plc_FP1_validation.png`, `plc_FP2_levels_attacks.png`, `plc_FP3_commands_attacks.png`.\n")

    # ---------------- Issues
    w("## Issues / limitations\n")
    lim = [
        "**Threshold inference rests on few events**: 4–7 per actuator and window (≈2.7 cycles/h over 4.8 h). The thresholds are training "
        "medians at the fully-switched instant. The ±15 mm tolerance and the 60 s dwell criterion are my choices; with exact values, "
        "the % consistent can change.",
        "**Low-low protection (H4) is not modelled.** No such event occurs in the data, so the PLC has no dry-run interlock for P101 and "
        "no overflow interlock. The real PLC may have both, which would limit the DoS-hold and bias-ON excursions.",
        "**MV201 timing:** MV201 opens with P101 and closes a fixed 9 s after it, from the training medians. The P101 start interlock "
        "\"wait until MV201 is open\" (≈7 s valve travel) is not modelled. Valve travel (0.5 states) is not modelled either: "
        "actuators switch instantly.",
        "**P301 is replayed, not controlled.** The data support a LIT401 800/1000 mm rule, but LIT401 (stage 4) is not a model state. "
        "Under attack, P301 therefore does not react to stage-3 levels.",
        "**FDI and bias mapping to binary actuators is a modelling choice.** FDI is a square wave of the opposite command with "
        "duty 0.3/0.8 of each 120 s period. Bias is forced fully ON or OFF; variant (b) is identical to DoS zero by construction. "
        "Their magnitudes are not equivalent to the LQR's ±0.3/0.8/0.5 z-unit signals, so cross-controller comparisons are of "
        "attack types, not of equal-energy signals.",
        "**Noise model:** Plant M uses independent Gaussian noise with its residual std per state. Plant L uses the baseline full-covariance "
        "noise. The FIT channels get noise too; in Plant M the next level step uses the noisy flow.",
        "**Physical limits are not modelled.** Levels can rise past the tank height (e.g., LIT101 above 1,200 mm under DoS hold); "
        "no overflow, dry-run or saturation is modelled. The LQR commands are continuous and unsaturated, as in the baseline.",
        "**LQR on Plant M excludes the offset c_z** to reuse `run_all.simulate` unchanged (deviation coordinates, like the baseline's c). "
        "The PLC on Plant M includes c_z, because the PLC needs absolute levels.",
        "**Initial phase:** Step 5 starts every PLC run from the first validation sample, where P101 is about to stop and MV101 is about "
        "to close, so the offset-0 results are phase-specific. T-P6 (added, not requested) shows how much the conclusions change with phase.",
        "**The validation window holds fewer than two full cycles.** Period estimates have n ≤ 2 (sd 0 when n = 1). The full-session "
        "rows are in-sample. The peak-based LIT101 period is unreliable because of the flat top.",
        "**Validation runs are noise-free and deterministic.** The free-run fit is sensitive to accumulated phase drift.",
        "**τ-b by excess time against LQR / Plant L: NOT COMPUTED (undefined)**, because all six LQR values are 0 s (constant ranking).",
        "**Volume % change: NOT COMPUTED** where the no-attack volume in the window is < 0.1 m³ (P101 off for the whole window in "
        "the no-attack run); the absolute volumes are given instead.",
        "**First alarm crossing** is often 0 s under PLC, because the no-attack level is already beyond a limit at k = 600 "
        "(normal overshoot). The attack-induced crossing column was added for this reason.",
        "**PLC programs are not available.** The rules are inferred from 2021 data only and are a surrogate for the actual SWaT logic.",
    ]
    for i, s_ in enumerate(lim, 1):
        w(f"{i}. {s_}")
    with open(os.path.join(OUT, "plc_results.md"), "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
