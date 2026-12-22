import json, os
import pandas as pd
import numpy as np

DATA = os.environ.get("ASTRA_DATA", os.path.dirname(os.path.abspath(__file__)))
TZ = "Asia/Kolkata"


def load_d1():
    df = pd.read_csv(os.path.join(DATA, "D1_indoor_bench_capture.csv"))
    t0 = pd.Timestamp("2026-08-03 17:11:22", tz=TZ)
    df["t"] = t0 + pd.to_timedelta(df.elapsed_s, unit="s")
    df = df.rename(columns={"moisture_pct": "moisture"})
    df["soil_valid"] = df.soil_temp_c > -100
    return df


def load_d2():
    df = pd.read_excel(os.path.join(DATA, "D2_indoor_bench_log.xlsx"))
    df["t"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d %b %Y %I:%M %p").dt.tz_localize(TZ)
    df = df.rename(columns={"Moisture %": "moisture", "Soil Temp C": "soil_temp_c",
                            "Air Temp C": "air_temp_c", "Humidity %": "humidity_pct",
                            "EC uS/cm": "ec_uscm"})
    return df.sort_values("t").reset_index(drop=True)


def load_d3(include_tail=True):
    d = json.load(open(os.path.join(DATA, "D3_outdoor_firebase_export.json")))
    df = pd.DataFrame.from_dict(d, orient="index")
    df["t"] = pd.to_datetime(df.timestamp, unit="ms", utc=True).dt.tz_convert(TZ)
    df = df.sort_values("t").reset_index(drop=True)
    df = df.rename(columns={"moisture_pct": "moisture"})
    dt = df.t.diff().dt.total_seconds()
    df["seg"] = (dt > 900).cumsum()
    if not include_tail:
        df = df[df.t < pd.Timestamp("2026-10-28 00:00", tz=TZ)].reset_index(drop=True)
    return df


def load_d4():
    df = pd.read_csv(os.path.join(DATA, "D4_decision_log.csv"), parse_dates=["t"])
    df["source"] = df.source.str.replace("\n", " ")
    df["action"] = df.action.str.replace("(cid:0)", "", regex=False).str.replace("\n", " ")
    return df


def kalman_1d(z, Q, R, x0=None, P0=1.0, valid=None):
    z = np.asarray(z, float)
    n = len(z)
    if valid is None:
        valid = np.ones(n, bool)
    x = np.empty(n); K_hist = np.empty(n)
    xh = z[np.argmax(valid)] if x0 is None else x0
    P = P0
    for k in range(n):
        Pp = P + Q
        if valid[k]:
            K = Pp / (Pp + R)
            xh = xh + K * (z[k] - xh)
            P = (1 - K) * Pp
        else:
            K = 0.0
            P = Pp
        x[k] = xh; K_hist[k] = K
    return x, K_hist


def estimate_R(z, w=5):
    z = pd.Series(np.asarray(z, float))
    trend = z.rolling(w, center=True, min_periods=1).mean()
    r = z - trend
    return float(np.sum(r**2) / (len(r) - 1))


def diff_var(x):
    d = np.diff(np.asarray(x, float))
    return float(np.sum(d**2) / (len(d) - 1))


def kss(Q, R):
    Pp = (Q + np.sqrt(Q**2 + 4 * Q * R)) / 2
    return Pp / (Pp + R)
