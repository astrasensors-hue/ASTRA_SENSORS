import sys, os, json, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from astra_data import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures") + os.sep
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 7.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 0.9, "legend.frameon": False, "pdf.fonttype": 42})
COL, FULL = 3.5, 7.16
sk = json.load(open(os.path.join(HERE, "stats_kalman.json")))
LUX_SAT = 54612

d3 = load_d3(include_tail=False)
d2 = load_d2().iloc[1:]
tz = d3.t.dt.tz
dist0, dist1 = pd.Timestamp("2026-10-14 12:00", tz=TZ), pd.Timestamp("2026-10-15 17:28", tz=TZ)

def gaps_nan(df, cols):
    df = df.copy(); dt = df.t.diff().dt.total_seconds()
    ins = df[dt > 900].copy(); ins["t"] = ins.t - pd.Timedelta("1min"); ins[cols] = np.nan
    return pd.concat([df, ins]).sort_values("t")

g = gaps_nan(d3, ["moisture", "air_temp_c", "soil_temp_c", "ec_uscm", "light_lux", "humidity_pct"])
fig, ax = plt.subplots(4, 1, figsize=(FULL, 5.0), sharex=True, gridspec_kw=dict(hspace=0.18))
for a in ax: a.axvspan(dist0, dist1, color="#efefef", zorder=0, lw=0)
ax[0].plot(g.t, g.moisture, color=BLUE)
clip = d3[(d3.moisture <= 0) | (d3.moisture >= 100)]
ax[0].plot(clip.t, clip.moisture, "o", ms=1.6, color=INK, mew=0, label="clipped sample (0 or 100 %)")
ax[0].set_ylabel("Moisture\nindex (%)"); ax[0].set_ylim(-5, 108); ax[0].legend(loc="upper right")
ax[0].text(dist0 + (dist1 - dist0) / 2, 101, "disturbed", ha="center", va="bottom", fontsize=6.5, color=INK2)
ax[1].plot(g.t, g.air_temp_c, color=ORANGE, label="air (DHT22)")
ax[1].plot(g.t, g.soil_temp_c, color=BLUE, label="soil (DS18B20)")
ax[1].set_ylabel("Temperature\n(°C)"); ax[1].legend(loc="upper right", ncol=2)
ax[2].plot(g.t, g.ec_uscm, color=AQUA); ax[2].set_ylabel("EC\n(µS/cm)")
ax[3].plot(g.t, g.light_lux / 1000, color=YELLOW)
ax[3].axhline(LUX_SAT / 1000, color=INK2, lw=0.6, ls="--")
ax[3].text(d3.t.iloc[-1], LUX_SAT / 1000 + 1.5, "BH1750 full scale 54.6 klx", ha="right", va="bottom", fontsize=6.5, color=INK2)
ax[3].set_ylabel("Illuminance\n(klx)"); ax[3].set_ylim(0, 62)
ax[3].xaxis.set_major_locator(mdates.DayLocator(interval=2, tz=tz))
ax[3].xaxis.set_major_formatter(mdates.DateFormatter("%d %b", tz=tz))
fig.align_ylabels(ax)
fig.savefig(OUT + "fig_d3_overview.pdf", bbox_inches="tight"); plt.close(fig)

w0, w1 = pd.Timestamp("2026-10-15 18:00", tz=TZ), pd.Timestamp("2026-10-21 18:00", tz=TZ)
dd = d3[(d3.t >= w0) & (d3.t < w1) & (d3.moisture > 0) & (d3.moisture < 100)].set_index("t")
dd["mres"] = dd.moisture - dd.moisture.rolling("24h", center=True, min_periods=50).median()
dd["sres"] = dd.soil_temp_c - dd.soil_temp_c.rolling("24h", center=True, min_periods=50).mean()
dd = dd.dropna(subset=["mres", "sres"])
lr = stats.linregress(dd.sres, dd.mres)
fig, ax = plt.subplots(2, 2, figsize=(FULL, 3.6), gridspec_kw=dict(hspace=0.55, wspace=0.28))
a = ax[0, 0]
a.plot(dd.sres, dd.mres, "o", ms=1.5, mew=0, color=BLUE, alpha=0.45)
xx = np.linspace(dd.sres.min(), dd.sres.max(), 10); a.plot(xx, lr.intercept + lr.slope * xx, color=INK, lw=1)
a.text(0.03, 0.95, f"slope {lr.slope:.2f} %/°C, r = {lr.rvalue:.2f}\nn = {len(dd)} (15–21 Oct)", transform=a.transAxes, va="top", fontsize=6.5)
a.set_xlabel("Soil-temperature anomaly (°C)"); a.set_ylabel("Moisture anomaly (%)"); a.set_title("(a) Capacitive channel vs. soil temperature", fontsize=7.5, loc="left")
a = ax[0, 1]
d3["date"] = d3.t.dt.date
daily = d3[(d3.t >= w0) & (d3.t < pd.Timestamp("2026-10-24", tz=TZ))].groupby("date").agg(m=("moisture", "mean"), ec=("ec_uscm", "mean"), n=("t", "size"))
daily = daily[daily.n > 200]
a.plot(daily.m, daily.ec, "o-", ms=4, color=AQUA, mec="white", mew=0.8)
for dte, r in daily.iterrows():
    a.annotate(pd.Timestamp(dte).strftime("%d"), (r.m, r.ec), textcoords="offset points", xytext=(4, 3), fontsize=6, color=INK2)
rs = stats.spearmanr(daily.m, daily.ec).correlation
a.text(0.03, 0.95, f"Spearman ρ = {rs:.2f}, {len(daily)} days", transform=a.transAxes, va="top", fontsize=6.5)
a.set_xlabel("Daily mean moisture index (%)"); a.set_ylabel("Daily mean EC (µS/cm)"); a.set_title("(b) Bulk EC tracks the outdoor dry-down", fontsize=7.5, loc="left")
hrs = (d2.t - d2.t.iloc[0]).dt.total_seconds() / 3600
for a, col, c, lab, ttl in [(ax[1, 0], "ec_uscm", AQUA, "EC (µS/cm)", "(c) Indoor II: EC drift"), (ax[1, 1], "moisture", BLUE, "Moisture index (%)", "(d) Indoor II: moisture over the same window")]:
    a.plot(hrs, d2[col], color=c); a.set_xlabel("Elapsed time (h), from 06 Oct 10:18"); a.set_ylabel(lab)
    a.axvline((pd.Timestamp("2026-10-07 13:00", tz=TZ) - d2.t.iloc[0]).total_seconds() / 3600, color=INK2, lw=0.6, ls="--")
    a.set_title(ttl, fontsize=7.5, loc="left")
fig.savefig(OUT + "fig_xsens.pdf", bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.3), gridspec_kw=dict(wspace=0.3))
a = ax[0]
for name, c in [("D1", INK2), ("D2", AQUA), ("D3", BLUE)]:
    sw = pd.DataFrame(sk[name]["sweep"])
    a.plot(sw.tau_min, sw.reduction_pct, "o-", color=c, ms=3.5, mec="white", mew=0.6)
    q01 = sw[sw.Q == 0.01].iloc[0]
    a.plot(q01.tau_min, q01.reduction_pct, "s", color=c, ms=6, mfc="white", mew=1.1)
    lab = {"D1": "Indoor I", "D2": "Indoor II", "D3": "Outdoor"}[name]
    last = sw.iloc[0]; a.text(last.tau_min + 3, last.reduction_pct, lab, fontsize=6.5, va="center", color=INK)
a.set_xscale("log"); a.set_xlabel("Filter time constant τ (min, log)"); a.set_ylabel("Δ-variance reduction (%)")
a.text(0.97, 0.05, "□ firmware Q = 0.01", transform=a.transAxes, ha="right", fontsize=6.5, color=INK2)
a.set_xlim(1.4, 260); a.set_title("(a) Smoothing vs. lag over Q ∈ [10⁻³, 1]", fontsize=7.5, loc="left")
a = ax[1]
w = d3[(d3.t >= pd.Timestamp("2026-10-24 04:00", tz=TZ)) & (d3.t < pd.Timestamp("2026-10-24 16:00", tz=TZ))]
R3 = sk["D3"]["R"]
z = w.moisture.values
for Q, c, lab in [(0.01, ORANGE, "Q = 0.01 (firmware)"), (0.3, AQUA, "Q = 0.3 (NIS ≈ 1)")]:
    x, _ = kalman_1d(z, Q, R3, x0=z[0])
    a.plot(w.t, x, color=c, lw=1.2, label=lab)
a.plot(w.t, z, "o", ms=2.4, mew=0, color=INK, alpha=0.6, label="raw (5-min samples)", zorder=3)
a.set_ylabel("Moisture index (%)"); a.legend(loc="upper right")
a.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=tz)); a.set_xlabel("24 Oct 2026 (IST)")
a.set_title("(b) Re-wetting step, Outdoor", fontsize=7.5, loc="left")
fig.savefig(OUT + "fig_kalman.pdf", bbox_inches="tight"); plt.close(fig)

df = load_d4()
df["tmpl"] = df.reason.map(lambda r: re.sub(r"\d+(\.\d+)?", "#", str(r)))
short = {
 "Soil moisture #% is at/above the #% threshold.": "Moisture ≥ threshold → OFF",
 "Moisture #% is below the #% threshold and no rain is expected today.": "Below threshold, no rain → ON",
 "Rain timing is unclear and there is no cooling trend -- asking farmer; will auto-water in # min if there is no response.": "Rain unclear → ask farmer",
 "Offline autonomy: soil moisture at/below crop's low threshold": "Firmware: ≤ band low → ON",
 "Override set to FORCE: watering will run regardless of the decision tree.": "FORCE override → ON",
 "Hardware failsafe: max continuous runtime exceeded": "Firmware failsafe → OFF",
 "Temperature baseline dropped #°C (>= #°C); re-checking in # min before watering.": "Cooling ≥ 4 °C → defer",
 "Farmer set the watering override to \"force\"": "Farmer sets FORCE",
 "Override cleared back to AUTO.": "Override cleared → AUTO",
 "Farmer set the watering override to \"auto\"": "Farmer sets AUTO",
 "Override set to PREVENT: auto-watering is disabled.": "PREVENT override → OFF",
 "Offline autonomy: soil moisture at/above crop's high threshold": "Firmware: ≥ band high → OFF",
 "Farmer answered the ask-farmer prompt: water now": "Farmer reply: water now",
 "Farmer answered the ASK_FARMER prompt directly.": "Prompt answered directly",
 "Farmer set the watering override to \"prevent\"": "Farmer sets PREVENT",
}
cnt = df.tmpl.map(short).value_counts().sort_values()
fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.6), gridspec_kw=dict(wspace=0.75, width_ratios=[1.05, 1]))
a = ax[0]
a.barh(range(len(cnt)), cnt.values, color=BLUE, height=0.7)
a.set_yticks(range(len(cnt))); a.set_yticklabels(cnt.index, fontsize=6.3)
a.set_xscale("log"); a.set_xlabel("Logged events (log)"); a.grid(axis="y", visible=False)
for i, v in enumerate(cnt.values): a.text(v * 1.12, i, str(v), va="center", fontsize=6, color=INK)
a.set_xlim(1, 12000); a.set_title("(a) All 5,471 events map to 15 reason templates", fontsize=7.5, loc="left")
a = ax[1]
fw = df[(df.source == "Firmware") & (df.t >= "2026-10-28 23:00") & (df.t <= "2026-10-29 08:40")]
on = fw[fw.action == "Pump ON"]; off = fw[fw.reason.str.contains("failsafe")]
for _, r in on.iterrows():
    nxt = fw[(fw.t > r.t) & (fw.action == "Pump OFF")]
    if len(nxt): a.axvspan(r.t, nxt.t.iloc[0], color="#cce3fd", lw=0, zorder=0)
a.plot(fw.t, fw.moist, "-", color=INK2, lw=0.6, zorder=1)
a.plot(off.t, off.moist, "v", color=ORANGE, ms=4, mec="white", mew=0.5, label="failsafe stop after 30 min;\nfirmware restarts within 2 s", zorder=3)
a.set_ylabel("Logged moisture (%)"); a.legend(loc="upper right", fontsize=6.3)
a.xaxis.set_major_locator(mdates.HourLocator(interval=2)); a.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M")); a.set_xlabel("28–29 Oct 2026; shading = pump commanded ON")
a.set_title("(b) Actuation without moisture response", fontsize=7.5, loc="left")
fig.savefig(OUT + "fig_declog.pdf", bbox_inches="tight"); plt.close(fig)
print("ok")
