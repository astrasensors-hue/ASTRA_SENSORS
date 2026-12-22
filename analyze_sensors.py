import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from astra_data import *
from scipy import stats, signal

out = {}
LUX_SAT = 54612.0

def integrity(df, nominal=300):
    dt = df.t.diff().dt.total_seconds().dropna()
    span = (df.t.iloc[-1] - df.t.iloc[0]).total_seconds()
    expected = span / nominal + 1
    gaps = dt[dt > 3 * nominal]
    return dict(n=int(len(df)), span_h=round(span / 3600, 2), expected=int(round(expected)),
                completeness_pct=round(100 * len(df) / expected, 1),
                n_gaps=int(len(gaps)), gap_total_h=round(float(gaps.sum() - len(gaps) * nominal) / 3600, 2),
                longest_gap_h=round(float(gaps.max()) / 3600, 2) if len(gaps) else 0.0,
                dt_median=round(float(dt.median()), 3),
                dt_iqr=[round(float(dt.quantile(.25)), 3), round(float(dt.quantile(.75)), 3)],
                within_5s=round(100 * float(((dt - nominal).abs() <= 5).mean()), 1))

d1, d2, d3all = load_d1(), load_d2(), load_d3()
d3 = load_d3(include_tail=False)
out["integrity"] = {"D1": integrity(d1), "D2": integrity(d2), "D3": integrity(d3all)}

dt3 = d3all.t.diff().dt.total_seconds().dropna()
normal = dt3[(dt3 > 250) & (dt3 < 350)]
out["integrity"]["D3"]["jitter_std_s"] = round(float(normal.std()), 3)
out["integrity"]["D3"]["jitter_mean_s"] = round(float(normal.mean()), 3)
out["integrity"]["D3"]["short_intervals"] = int((dt3 < 250).sum())

def faults(df, has_lux):
    f = dict(moist_zero=int((df.moisture <= 0).sum()), moist_full=int((df.moisture >= 100).sum()),
             soil_bus_fail=int((df.soil_temp_c < -100).sum()))
    if has_lux:
        f["lux_sat"] = int((df.light_lux >= LUX_SAT - 0.5).sum())
        f["lux_max"] = float(df.light_lux.max())
    return f
out["faults"] = {"D1": faults(d1, False), "D2": faults(d2, False), "D3": faults(d3all, True)}
tail = d3all[d3all.t >= pd.Timestamp("2026-10-28", tz=TZ)]
out["faults"]["D3_tail"] = dict(n=int(len(tail)), lux_max=float(tail.light_lux.max()),
                                moist_zero=int((tail.moisture <= 0).sum()))
day = d3[d3.light_lux > 1000]
out["faults"]["D3"]["lux_day_samples"] = int(len(day))
out["faults"]["D3"]["lux_sat_frac_day_pct"] = round(100 * float((day.light_lux >= LUX_SAT - .5).mean()), 1)
sat_days = d3[d3.light_lux >= LUX_SAT - .5].t.dt.date.unique()
out["faults"]["D3"]["lux_sat_days"] = [str(x) for x in sat_days]
frac = d3[(d3.light_lux % 1) != 0]
out["faults"]["D3"]["lux_fractional_from"] = str(frac.t.min()) if len(frac) else None
out["faults"]["D3"]["lux_max_after_frac"] = float(d3[d3.t >= frac.t.min()].light_lux.max()) if len(frac) else None

d3["date"] = d3.t.dt.date
full_days = []
for dte, g in d3.groupby("date"):
    if len(g) >= 270:
        full_days.append(dte)
rows = []
for dte in full_days:
    g = d3[d3.date == dte].set_index("t").sort_index()
    gi = g[["air_temp_c", "soil_temp_c", "light_lux", "moisture", "ec_uscm", "humidity_pct"]].resample("5min").mean().interpolate(limit=3)
    a = gi.air_temp_c - gi.air_temp_c.mean(); s = gi.soil_temp_c - gi.soil_temp_c.mean()
    a = a.fillna(0).values; s = s.fillna(0).values
    xc = signal.correlate(s, a, mode="full"); lags = signal.correlation_lags(len(s), len(a), mode="full")
    m = (lags >= -24) & (lags <= 36)
    lag = lags[m][np.argmax(xc[m])] * 5
    t_air_max = g.air_temp_c.idxmax(); t_soil_max = g.soil_temp_c.idxmax(); t_lux_max = g.light_lux.idxmax()
    rows.append(dict(date=str(dte), n=int(len(g)),
                     air_rng=float(g.air_temp_c.max() - g.air_temp_c.min()),
                     soil_rng=float(g.soil_temp_c.max() - g.soil_temp_c.min()),
                     air_max=float(g.air_temp_c.max()), soil_max=float(g.soil_temp_c.max()),
                     lux_max=float(g.light_lux.max()),
                     xc_lag_min=int(lag),
                     peak_lag_min=float((t_soil_max - t_air_max).total_seconds() / 60),
                     t_air_max=t_air_max.strftime("%H:%M"), t_soil_max=t_soil_max.strftime("%H:%M"),
                     moist_rng=float(g.moisture.max() - g.moisture.min())))
diurnal = pd.DataFrame(rows)
out["diurnal_days"] = rows
out["diurnal_summary"] = dict(n_days=int(len(diurnal)),
    air_rng_median=round(float(diurnal.air_rng.median()), 2),
    soil_rng_median=round(float(diurnal.soil_rng.median()), 2),
    amp_ratio_median=round(float((diurnal.soil_rng / diurnal.air_rng).median()), 2),
    xc_lag_median=float(diurnal.xc_lag_min.median()),
    xc_lag_range=[int(diurnal.xc_lag_min.min()), int(diurnal.xc_lag_min.max())],
    air_max_median=round(float(diurnal.air_max.median()), 1),
    air_max_max=float(diurnal.air_max.max()))
r_sa = stats.pearsonr(d3.air_temp_c, d3.soil_temp_c)
out["diurnal_summary"]["r_air_soil"] = round(float(r_sa[0]), 3)

d3["hour"] = d3.t.dt.hour + d3.t.dt.minute / 60
excess = []
for dte in full_days:
    g = d3[d3.date == dte]
    base = g[(g.hour >= 5.5) & (g.hour < 7)].air_temp_c.mean()
    dayg = g[(g.hour >= 9) & (g.hour <= 17)]
    excess.append(pd.DataFrame(dict(lux=dayg.light_lux, ex=dayg.air_temp_c - base, soil=dayg.soil_temp_c)))
ex = pd.concat(excess)
exu = ex[ex.lux < LUX_SAT - .5]
lr = stats.linregress(exu.lux / 1000, exu.ex)
out["dht22_radiative"] = dict(n=int(len(exu)), slope_C_per_klux=round(float(lr.slope), 3),
                              intercept=round(float(lr.intercept), 2), r=round(float(lr.rvalue), 3))

w0, w1 = pd.Timestamp("2026-10-15 18:00", tz=TZ), pd.Timestamp("2026-10-21 18:00", tz=TZ)
dd = d3[(d3.t >= w0) & (d3.t < w1) & (d3.moisture > 0) & (d3.moisture < 100)].copy()
dd = dd.set_index("t")
trend = dd.moisture.rolling("24h", center=True, min_periods=50).median()
dd["mres"] = dd.moisture - trend
dd["sres"] = dd.soil_temp_c - dd.soil_temp_c.rolling("24h", center=True, min_periods=50).mean()
dd = dd.dropna(subset=["mres", "sres"])
lr2 = stats.linregress(dd.sres, dd.mres)
out["moisture_temp_xsens"] = dict(window=[str(w0), str(w1)], n=int(len(dd)),
                                 slope_pct_per_C=round(float(lr2.slope), 3),
                                 r=round(float(lr2.rvalue), 3), p=float(lr2.pvalue))
nm = []
for dte, g in d3[(d3.t >= w0 - pd.Timedelta("6h")) & (d3.t < pd.Timestamp("2026-10-22 06:00", tz=TZ))].groupby("date"):
    gg = g[(g.hour >= 3) & (g.hour < 6)]
    if len(gg) > 20:
        nm.append(dict(date=str(dte), pre_dawn=round(float(gg.moisture.median()), 2)))
out["drydown_predawn"] = nm
pdn = pd.DataFrame(nm)
if len(pdn) > 2:
    x = np.arange(len(pdn)); l3 = stats.linregress(x, pdn.pre_dawn)
    out["drydown_rate_pct_per_day"] = round(float(l3.slope), 2)
sw = []
for dte, g in d3[(d3.t >= w0) & (d3.t < w1)].groupby("date"):
    if len(g) > 250:
        sw.append(float(g.moisture.max() - g.moisture.min()))
out["moisture_daily_swing"] = dict(median=round(float(np.median(sw)), 1), min=round(min(sw), 1), max=round(max(sw), 1), n=len(sw))

lr_ec_t = stats.linregress(dd.sres, dd.ec_uscm - dd.ec_uscm.rolling("24h", center=True, min_periods=50).median())
out["ec_temp_diurnal"] = dict(slope_uS_per_C=round(float(lr_ec_t.slope), 2), r=round(float(lr_ec_t.rvalue), 3))
daily = d3[(d3.t >= w0) & (d3.t < pd.Timestamp("2026-10-24 00:00", tz=TZ))].groupby("date").agg(m=("moisture", "mean"), ec=("ec_uscm", "mean"), n=("t", "size"))
daily = daily[daily.n > 200]
rr = stats.spearmanr(daily.m, daily.ec)
out["ec_vs_moisture_daily"] = dict(n_days=int(len(daily)), spearman=round(float(rr.correlation), 3), p=float(rr.pvalue),
                                   ec_first=round(float(daily.ec.iloc[0]), 1), ec_last=round(float(daily.ec.iloc[-1]), 1),
                                   m_first=round(float(daily.m.iloc[0]), 1), m_last=round(float(daily.m.iloc[-1]), 1))
d2v = d2.iloc[1:]
seg = d2v[d2v.t < pd.Timestamp("2026-10-07 13:00", tz=TZ)]
hrs = (seg.t - seg.t.iloc[0]).dt.total_seconds() / 3600
le = stats.linregress(hrs, seg.ec_uscm); lm = stats.linregress(hrs, seg.moisture)
out["d2_ec_drift"] = dict(hours=round(float(hrs.iloc[-1]), 1), ec_slope_uS_per_h=round(float(le.slope), 1), ec_r=round(float(le.rvalue), 3),
                          ec_start=round(float(seg.ec_uscm.iloc[:12].mean()), 1), ec_end=round(float(seg.ec_uscm.iloc[-12:].mean()), 1),
                          m_slope_pct_per_h=round(float(lm.slope), 3), m_start=round(float(seg.moisture.iloc[:12].mean()), 2),
                          m_end=round(float(seg.moisture.iloc[-12:].mean()), 2),
                          soil_temp_range=[float(seg.soil_temp_c.min()), float(seg.soil_temp_c.max())])
out["d2_late_drop"] = dict(m_at_13=float(d2v[d2v.t >= pd.Timestamp("2026-10-07 13:00", tz=TZ)].moisture.iloc[0]),
                           m_end=float(d2v.moisture.iloc[-1]))
def summ(df, cols):
    return {c: dict(min=round(float(df[c].min()), 2), max=round(float(df[c].max()), 2), mean=round(float(df[c].mean()), 2)) for c in cols}
out["summary_D2"] = summ(d2v, ["moisture", "soil_temp_c", "air_temp_c", "humidity_pct", "ec_uscm"])
d3v = d3[(d3.moisture > 0) & (d3.moisture < 100)]
out["summary_D3"] = summ(d3, ["soil_temp_c", "air_temp_c", "humidity_pct", "ec_uscm", "light_lux"])
out["summary_D3"]["moisture_unclipped"] = summ(d3v, ["moisture"])["moisture"]
d1v = d1[d1.soil_valid]
out["summary_D1"] = summ(d1v, ["moisture", "soil_temp_c", "air_temp_c", "humidity_pct"])

m = d3.set_index("t").moisture
inc = m.rolling("2h").max() - m.rolling("2h").min()
out["d3_disturbed_interval"] = ["2026-10-14 12:00", "2026-10-15 17:28"]

json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stats_sensors.json"), "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
