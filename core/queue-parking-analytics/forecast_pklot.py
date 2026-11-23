"""forecast_pklot.py - Hourly occupancy forecasting on PKLot (Seasonal-Naive vs Hour-of-Day Mean vs Prophet)."""
import sys, logging
import numpy as np
import pandas as pd
from pklot_study import parse

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


def build_hourly_series(days):
    rows = []
    for (lot, date_str), samples in days.items():
        for sec, st in samples:
            hour = int(sec // 3600)
            occ_pct = 100.0 * sum(st.values()) / max(len(st), 1)
            rows.append({"lot": lot, "date": date_str, "hour": hour, "occ_pct": occ_pct})
    df = pd.DataFrame(rows)
    hourly = df.groupby(["lot", "date", "hour"], as_index=False)["occ_pct"].mean()
    hourly["ds"] = pd.to_datetime(hourly["date"] + " " + hourly["hour"].astype(str).str.zfill(2) + ":00:00")
    return hourly.sort_values(["lot", "ds"]).reset_index(drop=True)


def evaluate_forecasts(hourly_df):
    results = []
    for lot, grp in hourly_df.groupby("lot"):
        dates = sorted(grp["date"].unique())
        if len(dates) < 10:
            continue
        train_dates, test_dates = set(dates[:-7]), set(dates[-7:])
        train = grp[grp["date"].isin(train_dates)].copy()
        test = grp[grp["date"].isin(test_dates)].copy()

        # 1. Hour-of-Day Mean Baseline
        hod_map = train.groupby("hour")["occ_pct"].mean().to_dict()
        overall_mean = train["occ_pct"].mean()
        pred_hod = test["hour"].map(lambda h: hod_map.get(h, overall_mean)).to_numpy()

        # 2. Seasonal-Naive Baseline (value from most recent prior recorded day at the same hour)
        hist_lookup = {}
        pred_snaive = []
        for _, r in grp.iterrows():
            h, val = int(r["hour"]), float(r["occ_pct"])
            if r["date"] in test_dates:
                pred_snaive.append(hist_lookup.get(h, hod_map.get(h, overall_mean)))
            hist_lookup[h] = val
        pred_snaive = np.array(pred_snaive)

        # 3. Prophet Forecaster
        try:
            from prophet import Prophet
            m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=False)
            m.fit(train[["ds", "occ_pct"]].rename(columns={"occ_pct": "y"}))
            fc = m.predict(test[["ds"]])
            pred_prophet = np.clip(fc["yhat"].to_numpy(), 0.0, 100.0)
        except Exception as exc:
            print(f"Prophet skipped on {lot}: {exc}")
            pred_prophet = np.full(len(test), np.nan)

        y_true = test["occ_pct"].to_numpy()
        for name, preds in [("Seasonal-Naive", pred_snaive), ("Hour-of-Day Mean", pred_hod), ("Prophet", pred_prophet)]:
            if np.isnan(preds).all():
                continue
            rmse = float(np.sqrt(np.mean((y_true - preds) ** 2)))
            mae = float(np.mean(np.abs(y_true - preds)))
            results.append({
                "lot": lot, "train_days": len(train_dates), "test_days": len(test_dates),
                "model": name, "RMSE_pp": round(rmse, 2), "MAE_pp": round(mae, 2)
            })
    return pd.DataFrame(results)


if __name__ == "__main__":
    days = parse(sys.argv[1])
    hourly = build_hourly_series(days)
    res_df = evaluate_forecasts(hourly)
    print("\n=== TABLE 3: Track P2 Hourly Occupancy Forecast Results (Last 7 Days Held Out Per Lot) ===")
    print(res_df.to_string(index=False))
    if len(sys.argv) > 2:
        res_df.to_csv(sys.argv[2], index=False)
