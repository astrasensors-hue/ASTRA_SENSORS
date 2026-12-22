import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from astra_data import *

DT = 300.0
QS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def segments(df, valid):
    dt = df.t.diff().dt.total_seconds().fillna(DT).values
    seg_id = np.cumsum((dt > 900) | ~valid)
    runs = []
    for s in np.unique(seg_id[valid]):
        idx = np.where((seg_id == s) & valid)[0]
        if len(idx) >= 24:
            runs.append(idx)
    return runs


def evaluate(z_runs, Q, R):
    num_raw = den_raw = num_f = 0.0
    nis = []
    n_tot = 0
    for z in z_runs:
        x, K = kalman_1d(z, Q, R)
        dr = np.diff(z); df_ = np.diff(x)
        num_raw += np.sum(dr**2); num_f += np.sum(df_**2); n_tot += len(dr)
        xh = z[0]; P = 1.0
        for k in range(1, len(z)):
            Pp = P + Q; S = Pp + R; nu = z[k] - xh
            if k > 12: nis.append(nu**2 / S)
            Kk = Pp / S; xh = xh + Kk * nu; P = (1 - Kk) * Pp
    return dict(var_raw=num_raw / (n_tot - 1), var_filt=num_f / (n_tot - 1),
                reduction_pct=100 * (1 - num_f / num_raw), nis_mean=float(np.mean(nis)))


out = {}
d1, d2 = load_d1(), load_d2()
d3 = load_d3(include_tail=False)
dist0, dist1 = pd.Timestamp("2026-10-14 12:00", tz=TZ), pd.Timestamp("2026-10-15 17:28", tz=TZ)

sets = {
    "D1": (d1, d1.soil_valid.values),
    "D2": (d2, np.asarray(d2.index > 0) & (d2.moisture > 0).values),
    "D3": (d3, ((d3.moisture > 0) & (d3.moisture < 100) & ~((d3.t >= dist0) & (d3.t < dist1))).values),
}
for name, (df, valid) in sets.items():
    runs = segments(df, valid)
    z_runs = [df.moisture.values[r] for r in runs]
    num = sum(np.sum((pd.Series(z) - pd.Series(z).rolling(5, center=True, min_periods=1).mean())**2) for z in z_runs)
    n = sum(len(z) for z in z_runs)
    R = float(num / (n - len(z_runs)))
    res = dict(n_valid=int(n), n_runs=len(z_runs), R=round(R, 4), sigma=round(np.sqrt(R), 3))
    sweep = []
    for Q in QS:
        e = evaluate(z_runs, Q, R)
        K = float(kss(Q, R))
        tau = -DT / np.log(1 - K) / 60
        sweep.append(dict(Q=Q, K=round(K, 4), tau_min=round(tau, 1), reduction_pct=round(e["reduction_pct"], 1),
                          nis=round(e["nis_mean"], 2), var_raw=round(e["var_raw"], 4), var_filt=round(e["var_filt"], 4)))
    res["sweep"] = sweep
    nis = np.array([s["nis"] for s in sweep]); lq = np.log10(QS)
    if nis.max() > 1 > nis.min():
        res["Q_nis1"] = round(float(10 ** np.interp(0, -np.log(nis), lq)), 4)
    out[name] = res

z = d1[d1.soil_valid].moisture.values
R1 = estimate_R(z); x, _ = kalman_1d(z, 0.01, R1)
out["D1_indicon_check"] = dict(R=round(R1, 5), K=round(float(kss(0.01, R1)), 4),
                               reduction=round(100 * (1 - diff_var(x) / diff_var(z)), 2))

m = d3.set_index("t").moisture
steps = []
for t0 in [pd.Timestamp("2026-10-24 05:00", tz=TZ), pd.Timestamp("2026-10-26 21:00", tz=TZ)]:
    w = d3[(d3.t >= t0) & (d3.t < t0 + pd.Timedelta("6h"))].reset_index(drop=True)
    z = w.moisture.values
    jmp = np.argmax(np.diff(z)) + 1
    pre = float(np.median(z[max(0, jmp - 6):jmp])); post = float(np.max(z[jmp:jmp + 6]))
    R3 = out["D3"]["R"]
    xf, _ = kalman_1d(z, 0.01, R3, x0=pre, P0=float(kss(0.01, R3)) * R3 / (1 - float(kss(0.01, R3))))
    target = pre + 0.63 * (post - pre)
    k63 = next((k for k in range(jmp, len(z)) if xf[k] >= target), None)
    steps.append(dict(t_step=str(w.t[jmp]), pre=round(pre, 2), post=round(post, 2),
                      samples_to_63=int(k63 - jmp + 1) if k63 is not None else None))
out["D3_steps"] = steps

json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stats_kalman.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
