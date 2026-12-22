import os, json
import numpy as np

FC, WP, ZR = 0.35, 0.12, 500.0
TAW = (FC - WP) * ZR
DAYS, NCYC = 120, 90
ET0_MU, ET0_SD, KC = 6.0, 1.2, 1.20
P_WET, G_K, G_TH = 0.30, 2.0, 7.0
PERC = 7.0
BASE_DEPTH, BASE_INT = 60.0, 4
TRIG, CAP, RAIN_GATE, SKILL = 0.55, 40.0, 10.0, 0.75


def season(rng, policy):
    et = np.clip(rng.normal(ET0_MU, ET0_SD, DAYS), 0, None) * KC
    rain = np.where(rng.random(DAYS) < P_WET, rng.gamma(G_K, G_TH, DAYS), 0.0)
    fc_ok = rng.random(DAYS) < SKILL
    S = TAW
    irr_total = 0.0; over = 0; n_irr = 0; stress_days = 0
    for d in range(DAYS):
        irr = 0.0
        if policy == "base":
            if d % BASE_INT == 0:
                irr = BASE_DEPTH
        else:
            tomorrow = rain[d + 1] if d + 1 < DAYS else 0.0
            fc_big = (tomorrow >= RAIN_GATE) if fc_ok[d] else (tomorrow < RAIN_GATE)
            if S < TRIG * TAW and not fc_big:
                irr = min(CAP, TAW - S)
        if irr > 0:
            n_irr += 1
        S_new = S + irr + rain[d] - et[d] - PERC
        if irr > 0 and S_new > TAW + 1e-9:
            over += 1
        S = min(max(S_new, 0.0), TAW)
        if S < 0.5 * TAW:
            stress_days += 1
        irr_total += irr
    return irr_total, over, n_irr, stress_days


res = {"base": [], "astra": []}
for c in range(NCYC):
    for pol in res:
        rng = np.random.default_rng(1000 + c)
        res[pol].append(season(rng, pol))
b = np.array(res["base"]); a = np.array(res["astra"])
red = 100 * (1 - a[:, 0] / b[:, 0])
over_red = 100 * (1 - a[:, 1].sum() / b[:, 1].sum())
out = dict(TAW_mm=TAW, base_irr_mm_mean=round(float(b[:, 0].mean()), 1), astra_irr_mm_mean=round(float(a[:, 0].mean()), 1),
           reduction_pct_mean=round(float(red.mean()), 1), reduction_pct_p5_p95=[round(float(np.percentile(red, 5)), 1), round(float(np.percentile(red, 95)), 1)],
           over_events_base=int(b[:, 1].sum()), over_events_astra=int(a[:, 1].sum()), over_reduction_pct=round(float(over_red), 1),
           n_irr_base=float(b[:, 2].mean()), n_irr_astra=round(float(a[:, 2].mean()), 1),
           stress_days_base=round(float(b[:, 3].mean()), 1), stress_days_astra=round(float(a[:, 3].mean()), 1))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stats_projection.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
