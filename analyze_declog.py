import sys, os, json, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from astra_data import *

df = load_d4().sort_values("t", kind="stable").reset_index(drop=True)
df["tmpl"] = df.reason.map(lambda r: re.sub(r"\d+(\.\d+)?", "#", str(r)))
out = {}
out["n"] = int(len(df)); out["start"] = str(df.t.min()); out["end"] = str(df.t.max())
out["span_days"] = round((df.t.max() - df.t.min()).total_seconds() / 86400, 2)
out["by_source"] = df.source.value_counts().to_dict()
out["by_action"] = df.action.value_counts().to_dict()
out["n_templates"] = int(df.tmpl.nunique())
out["reason_present_pct"] = round(100 * float(df.reason.notna().mean()), 2)
out["templates"] = df.tmpl.value_counts().to_dict()
out["active_days"] = sorted({str(x) for x in df.t.dt.date})

be = df[df.source == "backend_engine"].copy()
dt = be.t.diff().dt.total_seconds().dropna()
out["backend"] = dict(n=int(len(be)), dt_median_s=float(dt.median()),
                      dt_p10_s=float(dt.quantile(.1)), dt_p90_s=float(dt.quantile(.9)))
be["key"] = be.action + "|" + be.tmpl
changes = int((be.key != be.key.shift()).sum())
pump_changes = int((be.action != be.action.shift()).sum() - 1)
out["backend"].update(decision_changes=changes, pump_state_changes=pump_changes,
                      redundancy_pct=round(100 * (1 - changes / len(be)), 1))
thr = be.reason.str.extract(r"the (\d+)% threshold")[0].dropna().astype(int)
out["backend"]["thresholds_used"] = thr.value_counts().sort_index().to_dict()
be["pct"] = be.reason.str.extract(r"(?:Moisture|moisture) (\d+(?:\.\d+)?)%")[0].astype(float)
m = be.pct.notna()
out["backend"]["reason_vs_field_agree_pct"] = round(100 * float((be.pct[m] - be.moist[m]).abs().le(0.05).mean()), 1)
run = (be.pct != be.pct.shift()).cumsum()
g = be[m].groupby(run[m]).agg(v=("pct", "first"), t0=("t", "min"), t1=("t", "max"), n=("t", "size"))
g["dur_h"] = (g.t1 - g.t0).dt.total_seconds() / 3600
top = g.sort_values("dur_h", ascending=False).iloc[0]
out["backend"]["longest_constant_input"] = dict(value=float(top.v), hours=round(float(top.dur_h), 1), n=int(top.n),
                                                 t0=str(top.t0), t1=str(top.t1))

fw = df[df.source == "Firmware"].copy()
out["firmware"] = dict(n=int(len(fw)),
    low_on=int(fw.reason.str.contains("at/below").sum()),
    high_off=int(fw.reason.str.contains("at/above").sum()),
    failsafe=int(fw.reason.str.contains("failsafe").sum()))
on_t = None; runs = []; restarts = []; resp = []
last_fs = None
for _, r in fw.iterrows():
    if r.action == "Pump ON":
        if last_fs is not None:
            restarts.append((r.t - last_fs).total_seconds()); last_fs = None
        on_t = r;
    elif r.action == "Pump OFF" and on_t is not None:
        dur = (r.t - on_t.t).total_seconds() / 60
        kind = "failsafe" if "failsafe" in r.reason else "high"
        runs.append(dict(dur_min=dur, kind=kind, m_on=on_t.moist, m_off=r.moist))
        if kind == "failsafe":
            last_fs = r.t
        on_t = None
runs = pd.DataFrame(runs)
fs = runs[runs.kind == "failsafe"]
out["firmware"].update(
    failsafe_runtime_min_median=round(float(fs.dur_min.median()), 2),
    failsafe_runtime_min_range=[round(float(fs.dur_min.min()), 2), round(float(fs.dur_min.max()), 2)],
    restart_after_failsafe_s_median=float(np.median(restarts)), restart_after_failsafe_s_max=float(np.max(restarts)),
    n_restarts=len(restarts), restarts_within_5s=int(sum(1 for x in restarts if x <= 5)),
    commanded_on_h=round(float(runs.dur_min.sum()) / 60, 2))
ep = fw[(fw.t >= "2026-10-28 23:00") & (fw.t <= "2026-10-29 08:30")]
eps = runs.iloc[: len(ep[ep.reason.str.contains("failsafe")])]
out["firmware"]["night_episode"] = dict(t0=str(ep.t.min()), t1=str(ep[ep.reason.str.contains("failsafe")].t.max()),
    failsafe_cycles=int(ep.reason.str.contains("failsafe").sum()),
    m_start=float(ep.moist.iloc[0]), m_min=float(ep.moist.min()),
    on_hours=round(float(eps.dur_min.sum()) / 60, 2),
    cycles_without_rise=int((eps.m_off <= eps.m_on + 1.0).sum()))
hi = runs[runs.kind == "high"]
out["firmware"]["high_runs_min"] = [round(float(x), 2) for x in hi.dur_min]

ov = df[df.source == "Farmer Override"]
lat = []
for _, r in ov.iterrows():
    mode = "FORCE" if "force" in r.reason else ("PREVENT" if "prevent" in r.reason else "AUTO")
    pat = {"FORCE": "Override set to FORCE", "PREVENT": "Override set to PREVENT", "AUTO": "cleared back to AUTO"}[mode]
    nxt = df[(df.t >= r.t) & (df.source.isin(["backend_engine", "Watering Engine"])) & (df.reason.str.contains(pat, regex=False))]
    if mode == "AUTO":
        nxt = df[(df.t >= r.t) & (df.source.isin(["backend_engine", "Watering Engine"])) & (~df.reason.str.contains("Override set", regex=False))]
    if len(nxt):
        lat.append(dict(mode=mode, s=(nxt.t.iloc[0] - r.t).total_seconds()))
lat = pd.DataFrame(lat)
out["overrides_slowest"] = lat.sort_values("s").tail(2).to_dict("records")
out["overrides"] = dict(n=int(len(ov)), by_mode=lat["mode"].value_counts().to_dict(),
                        ack_s_median=float(lat.s.median()), ack_s_max=float(lat.s.max()),
                        ack_within_2s_pct=round(100 * float((lat.s <= 2).mean()), 1))
fr = df[df.source == "Farmer Response"]
ask = df[df.tmpl.str.startswith("Rain timing is unclear")]
out["ask_farmer"] = dict(prompts=int(len(ask)), prompt_episodes=int((ask.t.diff().dt.total_seconds().fillna(1e9) > 600).sum()),
                         water_now_replies=int(len(fr)),
                         direct_answers=int(df.tmpl.str.contains("ASK_FARMER prompt directly").sum()),
                         auto_water_timeout_logged=int(df.reason.str.contains("auto-watered|timeout|no response received", case=False).sum()))
defer = df[df.tmpl.str.startswith("Temperature baseline dropped")]
drops = defer.reason.str.extract(r"dropped (\d+(?:\.\d+)?)")[0].astype(float)
out["cooling_defer"] = dict(n=int(len(defer)), drop_C_range=[float(drops.min()), float(drops.max())])
out["no_rain_irrigate"] = int(df.tmpl.str.startswith("Moisture #% is below").sum())

ck = df[df.check.notna()].copy()
lo_hi = ck.band.str.split("–", expand=True).astype(float)
ck["lo"], ck["hi"] = lo_hi[0], lo_hi[1]
ck["zone"] = np.where(ck.moist < ck.lo, "below", np.where(ck.moist > ck.hi, "above", "inside"))
ck["on"] = ck.action.eq("Pump ON")
tab = pd.crosstab([ck.zone, ck.on], ck.check)
out["checker"] = dict(n=int(len(ck)), by_source=ck.source.value_counts().to_dict(),
                      consistent=int((ck.check == "Consistent").sum()), flagged=int((ck.check == "Flagged").sum()),
                      table={f"{z}|{'ON' if o else 'OFF'}": {c: int(v) for c, v in row.items()} for (z, o), row in tab.iterrows()})
pred = np.where((ck.on & (ck.zone == "below")) | (~ck.on & (ck.zone == "above")), "Consistent", "Flagged")
out["checker"]["rule_match_pct"] = round(100 * float((pred == ck.check).mean()), 1)
fl = ck[ck.check == "Flagged"]
cat = np.select([fl.reason.str.contains("failsafe"), fl.reason.str.contains("FORCE"),
                 fl.reason.str.contains("PREVENT"), fl.reason.str.contains("asking farmer|re-checking"),
                 fl.zone.eq("inside")],
                ["failsafe stop below band", "FORCE override", "PREVENT override", "ask-farmer / cooling hold", "threshold decision inside band"],
                default="other")
out["checker"]["flag_categories"] = pd.Series(cat).value_counts().to_dict()
out["checker"]["other_examples"] = fl[cat == "other"][["t", "source", "action", "reason", "moist", "band"]].astype(str).to_dict("records")
we = df[df.source == "Watering Engine"].copy()
we["pct"] = we.reason.str.extract(r"(?:Moisture|moisture) (\d+(?:\.\d+)?)%")[0].astype(float)
mm = we.pct.notna()
out["watering_engine"] = dict(n=int(len(we)), with_value=int(mm.sum()),
                              mismatch_gt5=int(((we.pct - we.moist).abs() > 5)[mm].sum()))
w31 = ck[(ck.t >= "2026-10-31 13:00") & (ck.t <= "2026-10-31 14:30")]
out["checker"]["bands_31oct"] = w31.band.value_counts().to_dict()
bands = df[df.band.notna()][["t", "band"]].copy()
bands["lo"] = bands.band.str.split("–").str[0].astype(float)
bthr = be.assign(thr=be.reason.str.extract(r"the (\d+)% threshold")[0].astype(float)).dropna(subset=["thr"])
mg = pd.merge_asof(bthr.sort_values("t"), bands.sort_values("t"), on="t", direction="backward", tolerance=pd.Timedelta("30min"))
mg = mg.dropna(subset=["lo"])
out["threshold_alignment"] = dict(n=int(len(mg)), aligned_pct=round(100 * float((mg.thr == mg.lo).mean()), 1),
                                  pairs=mg.groupby(["thr", "lo"]).size().rename("n").reset_index().to_dict("records"))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stats_declog.json"), "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k != "templates"}, indent=1, default=str))
