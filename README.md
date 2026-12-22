# ASTRA — Supplementary Material

**Paper:** ASTRA: An Offline-First, Decision-Traceable Edge Sensing and Irrigation-Advisory System for Smallholder Farms—Multi-Environment Sensor Characterization and Decision-Log Audit

**Author:** Rahas Sharma, Kendriya Vidyalaya No. 1 Akhnoor, Jammu, India  
**Contact:** rahas.sudan10@gmail.com  
**Submitted to:** IEEE Sensors Journal (Regular Paper)

---

## Datasets

| File | Description |
|------|-------------|
| `D1_indoor_bench_capture.csv` | Indoor bench I — 3–4 Aug 2026, 24.5 h, 295 samples (moisture, soil temp, air temp, humidity) |
| `D2_indoor_bench_log.xlsx` | Indoor bench II — 6–7 Oct 2026, 34.7 h, 414 samples (moisture, soil temp, air temp, humidity, EC) |
| `D3_outdoor_firebase_export.json` | Outdoor field capture — 12–28 Oct 2026, 16 days, 3,957 samples (moisture, soil temp, air temp, humidity, EC, illuminance) |
| `D4_decision_log.csv` | Decision log — 28 Oct – 3 Nov 2026, 6 days, 5,471 events (source, action, reason, moisture value, band, check) |

All four original datasets are included in this package.

D1 is also publicly available at: https://github.com/astraindicon-beep/ASTRA_INDICON

---

## Scripts

All scripts are Python 3 and require: `pandas`, `numpy`, `scipy`, `matplotlib`, `openpyxl`.

### Data loading — `astra_data.py`
Shared loader module used by all other scripts. By default it looks for dataset files in the same directory as the script. Override with `ASTRA_DATA` environment variable if needed. Contains:
- `load_d1()` — loads D1 from `D1_indoor_bench_capture.csv`
- `load_d2()` — loads D2 from `D2_indoor_bench_log.xlsx`
- `load_d3()` — loads D3 from `D3_outdoor_firebase_export.json`
- `load_d4()` — loads D4 from `D4_decision_log.csv`
- `kalman_1d()` — scalar random-walk Kalman filter (Eq. 1–2 in the paper)
- `estimate_R()` — measurement variance estimator (centred moving-average residual)

### Analysis scripts — produce the statistics JSON files

| Script | Output | Paper sections | Datasets used |
|--------|--------|---------------|---------------|
| `analyze_sensors.py` | `stats_sensors.json` | V-A (integrity), V-B (thermal), V-C (cross-sensitivity), V-D (EC) | D1, D2, D3 |
| `analyze_kalman.py` | `stats_kalman.json` | V-E (Kalman filter assessment, Table IV) | D1, D2, D3 |
| `analyze_declog.py` | `stats_declog.json` | V-F (decision-log audit, Table V) | D4 |
| `simulate_projection.py` | `stats_projection.json` | VI (water-balance projection) | None (Monte Carlo simulation) |

### Figure generation — `make_figures.py`

Produces all four multi-panel figures as vector PDFs. Requires the stats JSON files and datasets.

| Figure | File | Panels | Datasets used | Description |
|--------|------|--------|---------------|-------------|
| Fig. 3 | `fig_d3_overview.pdf` | 4 panels (moisture, temperature, EC, illuminance) | D3 | Outdoor capture D3 time series (12–27 Oct 2026). Shows clipped samples, disturbed interval, BH1750 saturation line. |
| Fig. 4 | `fig_xsens.pdf` | 4 panels: (a) scatter, (b) scatter, (c) line, (d) line | D2, D3 | (a) Detrended moisture vs. soil temperature anomaly — cross-sensitivity slope +1.50 %/°C. (b) Daily mean EC vs. daily mean moisture — Spearman ρ = 0.89. (c) Indoor II EC drift over 26.6 h. (d) Indoor II moisture over the same window. |
| Fig. 5 | `fig_kalman.pdf` | 2 panels: (a) line, (b) line | D1, D2, D3 | (a) Difference-variance reduction vs. filter time constant τ for Q ∈ [10⁻³, 1] across D1–D3. Squares mark firmware Q = 0.01. (b) Re-wetting step response on 24 Oct comparing Q = 0.01 (firmware) vs. Q = 0.3 (NIS ≈ 1). |
| Fig. 6 | `fig_declog.pdf` | 2 panels: (a) bar, (b) line | D4 | (a) Horizontal bar chart: all 5,471 events mapped to 15 reason templates (log scale). (b) Firmware log on night of 28–29 Oct showing actuation-without-moisture-response fault (19 failsafe cycles). |

### Other scripts

| Script | Purpose |
|--------|---------|
| `parse_declog.py` | Parses the 421-page decision-log PDF export into `declog.csv` using `pdfplumber`. Usage: `python parse_declog.py <input.pdf> <output.csv>` |

---

## Statistics JSON files

Each analysis script writes a JSON file containing every computed statistic referenced in the paper. These allow independent verification without re-running the analysis.

| File | Key contents |
|------|-------------|
| `stats_sensors.json` | Integrity (completeness, gaps, jitter), faults (clipping, saturation, bus failures), diurnal thermal analysis (daily ranges, cross-correlation lags, amplitude ratios), cross-sensitivity (slope, r, n), EC behaviour (drift rate, Spearman correlation), DHT22 radiative loading |
| `stats_kalman.json` | Per-dataset: measurement variance R, Q-sweep results (K, τ, variance reduction, NIS), NIS-consistent Q*, step-tracking on re-wetting events |
| `stats_declog.json` | Event counts by source/action, template distribution, backend cadence/redundancy, firmware autonomy (failsafe runs, restart latency, overnight episode), override acknowledgement latency, ask-farmer prompts, consistency checker (Consistent/Flagged breakdown, flag categories, rule reconstruction accuracy) |
| `stats_projection.json` | Monte Carlo results: base vs. ASTRA irrigation totals, reduction percentage (mean + 5th–95th CI), over-irrigation events, stress days |

---

## How to reproduce

```bash
# All datasets are in the same folder as the scripts.
# If you move the data elsewhere, set:
#   export ASTRA_DATA=/path/to/data

# Run analysis scripts (order matters: sensors first, then kalman, then declog)
python -I analyze_sensors.py
python -I analyze_kalman.py
python -I analyze_declog.py
python -I simulate_projection.py

# Generate figures (requires stats JSONs to exist)
python -I make_figures.py
```

All numbers in Sections V–VI of the manuscript are traceable to the stats JSON files produced by these scripts.

---

## Paper figures not generated by these scripts

| Figure | Description | Source |
|--------|-------------|--------|
| Fig. 1 | ASTRA architecture (3-layer block diagram) | TikZ in `main.tex` |
| Fig. 2 | Decision engine rule tree | TikZ in `main.tex` |
| Tables I–V | All tables | LaTeX in `main.tex`, numbers from stats JSONs |
| Graphical abstract | System overview for IEEE portal | Standalone TikZ (`graphical_abstract.tex`) |
