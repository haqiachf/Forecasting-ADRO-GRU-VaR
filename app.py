"""Fixed 90:10 ADRO GRU dashboard using the local Colab output bundle."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, redirect, render_template, request, session, url_for

BASE_DIR = Path(__file__).resolve().parent
MODEL_OUTPUT_DIR = BASE_DIR / "adro_gru_haqi_90_10_outputs"
DATA_PATH = MODEL_OUTPUT_DIR / "data" / "adro_usdidr.csv"
MODEL_EVALUATION_PATH = MODEL_OUTPUT_DIR / "data" / "best_model_summary.csv"
DM_SUMMARY_PATH = MODEL_OUTPUT_DIR / "data" / "diebold_mariano_summary.csv"
VALIDATION_SUMMARY_PATH = BASE_DIR / "data" / "validation_loss_summary.csv"
RECURSIVE_FORECAST_PATH = (
    BASE_DIR / "adro_gru_experiment_20261113_outputs" / "predictions" / "five_step_recursive_forecast.csv"
)
DEPLOYMENT_DIRS = {
    group: MODEL_OUTPUT_DIR / "deployment" / f"input_{group.lower()}"
    for group in ("A", "B")
}

FIXED_TRAIN_PERCENT = 90
MAX_FORECAST_DAYS = 5
VAR_CONFIDENCE = 95
DEFAULT_INVESTMENT = 1_000_000

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or os.urandom(32)


@app.template_filter("angka_id")
def format_id_number(value: float, digits: int = 2) -> str:
    return f"{value:,.{digits}f}".translate(str.maketrans(",.", ".,"))


def _load_evaluation(group: str, summary: pd.DataFrame) -> tuple[dict, list]:
    config_path = DEPLOYMENT_DIRS[group] / "deployment_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    experiment_id = config["experiment_id"]
    selected = summary.loc[summary["Selection"].eq(f"Best Input {group}")]
    if len(selected) != 1 or selected.iloc[0]["experiment_id"] != experiment_id:
        raise ValueError(f"Ringkasan hasil dan konfigurasi model {group} tidak cocok.")
    metrics = selected.iloc[0].to_dict()
    metrics["MSE"] = metrics.get("MSE", metrics["RMSE"] ** 2)
    predictions = pd.read_csv(
        MODEL_OUTPUT_DIR / "predictions" / f"{experiment_id}_predictions.csv",
        parse_dates=["Date"],
    )
    actual_prediction = [
        {
            "date": row.Date.strftime("%Y-%m-%d"),
            "actual": float(row.Actual_ADRO_Close),
            "predicted": float(row.Predicted_ADRO_Close),
        }
        for row in predictions.dropna(
            subset=["Date", "Actual_ADRO_Close", "Predicted_ADRO_Close"]
        ).itertuples(index=False)
    ]
    return metrics, actual_prediction


def _load_app_data() -> dict:
    frame = pd.read_csv(DATA_PATH)
    required = {"Date", "ADRO_Close", "USDIDR_Close"}
    if not required.issubset(frame.columns):
        missing = ", ".join(sorted(required.difference(frame.columns)))
        raise ValueError(f"Kolom wajib tidak ditemukan pada data penelitian: {missing}.")
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    for col in ("ADRO_Close", "USDIDR_Close"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = (frame.dropna(subset=["Date", "ADRO_Close", "USDIDR_Close"])
             .sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True))
    if len(frame) < 20:
        raise ValueError("Data penelitian tidak cukup untuk pembagian 90:10 dan window GRU.")
    if not (frame[["ADRO_Close", "USDIDR_Close"]] > 0).all().all():
        raise ValueError("Harga penutupan ADRO dan kurs USD/IDR harus lebih besar dari nol.")

    split_index = int(len(frame) * FIXED_TRAIN_PERCENT / 100)
    summary = pd.read_csv(MODEL_EVALUATION_PATH)
    eval_metrics, actual_prediction = _load_evaluation("A", summary)
    eval_metrics_b, actual_prediction_b = _load_evaluation("B", summary)
    validation = pd.read_csv(VALIDATION_SUMMARY_PATH).set_index("experiment_id")
    dm_summary = pd.read_csv(DM_SUMMARY_PATH)
    dm_summary = dm_summary.loc[
        dm_summary["model_A"].eq(eval_metrics["experiment_id"])
        & dm_summary["model_B"].eq(eval_metrics_b["experiment_id"])
    ]

    latest = frame.iloc[-1]
    return {
        "row_count": int(len(frame)),
        "date_start": frame["Date"].min().strftime("%Y-%m-%d"),
        "date_end": frame["Date"].max().strftime("%Y-%m-%d"),
        "last_price": float(latest["ADRO_Close"]),
        "last_usdidr": float(latest["USDIDR_Close"]),
        "history": [{"date": r.Date.strftime("%Y-%m-%d"), "price": float(r.ADRO_Close)}
                    for r in frame.tail(180)[["Date", "ADRO_Close"]].itertuples(index=False)],
        "usdidr_history": [{"date": r.Date.strftime("%Y-%m-%d"), "rate": float(r.USDIDR_Close)}
                           for r in frame.tail(180)[["Date", "USDIDR_Close"]].itertuples(index=False)],
        "actual_prediction": actual_prediction,
        "actual_prediction_b": actual_prediction_b,
        "validation_a": validation.loc[eval_metrics["experiment_id"]].to_dict(),
        "validation_b": validation.loc[eval_metrics_b["experiment_id"]].to_dict(),
        "eval_metrics": eval_metrics,
        "eval_metrics_b": eval_metrics_b,
        "best_experiment": summary.loc[summary["Selection"].eq("Best Overall"), "experiment_id"].iloc[0],
        "dm_results": dm_summary.to_dict("records"),
        "split_index": split_index,
        "test_rows": int(len(frame) - split_index),
        "test_prices": frame["ADRO_Close"].iloc[split_index:].to_numpy(dtype=float),
        "forecast_features": frame[["ADRO_Close", "USDIDR_Close"]],
    }


try:
    DASHBOARD_DATA = _load_app_data()
    DATA_ERROR = None
except (OSError, ValueError, KeyError) as exc:
    DASHBOARD_DATA = None
    DATA_ERROR = str(exc)


@lru_cache(maxsize=2)
def _load_predictor(group: str):
    deployment_dir = DEPLOYMENT_DIRS[group]
    try:
        import joblib
        from tensorflow.keras.models import load_model
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "TensorFlow gagal dimuat. Aktifkan .venv pada folder Project, jalankan "
            "python -m pip install -r requirements.txt, lalu mulai ulang Flask."
        ) from exc
    return (
        load_model(deployment_dir / "model.keras", compile=False),
        joblib.load(deployment_dir / "input_scaler.joblib"),
        joblib.load(deployment_dir / "target_scaler.joblib"),
    )


@lru_cache(maxsize=1)
def forecast_prices() -> dict:
    if DASHBOARD_DATA is None:
        raise ValueError(DATA_ERROR or "Data penelitian belum siap.")

    forecast_date = (pd.Timestamp(DASHBOARD_DATA["date_end"]) + pd.offsets.BDay(1)).date().isoformat()
    frame = DASHBOARD_DATA["forecast_features"]
    last_price = DASHBOARD_DATA["last_price"]
    forecasts = {}
    for group, result_key, features in (
        ("A", "adro", ["ADRO_Close"]),
        ("B", "adro_usdidr", ["ADRO_Close", "USDIDR_Close"]),
    ):
        model, input_scaler, target_scaler = _load_predictor(group)
        window = int(model.input_shape[1])
        latest_window = frame[features].tail(window)
        if len(latest_window) != window:
            raise ValueError(f"Model {group} memerlukan {window} observasi terakhir.")
        scaled = input_scaler.transform(latest_window)
        model_input = scaled.reshape(1, window, len(features)).astype(np.float32)
        predicted = model.predict(model_input, verbose=0)
        price = float(target_scaler.inverse_transform(predicted.reshape(-1, 1))[0, 0])
        if not np.isfinite(price) or price <= 0:
            raise ValueError(f"Prediksi harga Model {group} tidak valid.")
        result = {
            "step": 1,
            "date": forecast_date,
            "price": price,
            "return_pct": (price - last_price) / last_price * 100,
        }
        if group == "B":
            result["usdidr_assumption"] = DASHBOARD_DATA["last_usdidr"]
        forecasts[result_key] = [result]
    return forecasts


@lru_cache(maxsize=1)
def load_recursive_forecasts() -> dict:
    if DASHBOARD_DATA is None:
        raise ValueError(DATA_ERROR or "Data penelitian belum siap.")
    if not RECURSIVE_FORECAST_PATH.is_file():
        raise FileNotFoundError(f"Arsip prediksi lima hari tidak ditemukan: {RECURSIVE_FORECAST_PATH}")

    archive = pd.read_csv(RECURSIVE_FORECAST_PATH)
    forecasts = {}
    for group, key, metrics_key in (("A", "adro", "eval_metrics"), ("B", "adro_usdidr", "eval_metrics_b")):
        experiment = DASHBOARD_DATA[metrics_key]["experiment_id"]
        rows = archive.loc[
            archive["split_ratio"].eq("90:10")
            & archive["input_group"].eq(group)
            & archive["experiment_id"].eq(f"S90_{experiment}")
            & archive["last_observed_data_date"].eq(DASHBOARD_DATA["date_end"])
            & archive["last_actual_ADRO_Close"].eq(DASHBOARD_DATA["last_price"])
        ].sort_values("horizon_step")
        if rows["horizon_step"].tolist() != list(range(1, MAX_FORECAST_DAYS + 1)):
            raise ValueError(f"Arsip prediksi lima hari untuk Model {group} tidak lengkap atau tidak cocok.")

        results = []
        for row in rows.itertuples(index=False):
            result = {
                "step": int(row.horizon_step),
                "date": row.display_forecast_date,
                "price": float(row.predicted_ADRO_Close),
                "return_pct": float(row.predicted_step_simple_return) * 100,
            }
            if group == "B":
                result["usdidr_assumption"] = float(row.future_USDIDR_assumption)
            results.append(result)
        forecasts[key] = results
    return forecasts


def calculate_var(investment: float, forecasts: dict) -> dict:
    if not np.isfinite(investment) or investment <= 0:
        raise ValueError("Nilai investasi harus lebih besar dari nol.")

    horizon = len(forecasts["adro"])
    test_prices = DASHBOARD_DATA["test_prices"]
    if test_prices.size <= horizon:
        raise ValueError("Harga pada data uji tidak cukup untuk menghitung VaR pada horizon ini.")
    historical_returns = (test_prices[horizon:] - test_prices[:-horizon]) / test_prices[:-horizon]
    last_price = test_prices[-1]
    percentile = 100 - VAR_CONFIDENCE

    results = {}
    for group, key in (("A", "adro"), ("B", "adro_usdidr")):
        forecast = forecasts[key][-1]
        predicted_return = float((forecast["price"] - last_price) / last_price)
        profit_loss = investment * predicted_return
        projected_value = investment + profit_loss
        if not np.isfinite(projected_value):
            raise ValueError("Nilai investasi terlalu besar untuk dihitung.")
        rounded_change = round(profit_loss, 2)
        direction = "loss" if rounded_change < 0 else "gain" if rounded_change > 0 else "flat"
        returns = np.append(historical_returns, predicted_return)
        threshold = float(np.percentile(returns, percentile))
        loss = max(0.0, -threshold)
        results[group] = {
            "confidence": VAR_CONFIDENCE,
            "investment": investment,
            "threshold_return_pct": threshold * 100,
            "loss_pct": loss * 100,
            "amount": investment * loss,
            "observations": len(returns),
            "horizon_days": horizon,
            "predicted_return_pct": predicted_return * 100,
            "projection": {
                "profit_loss": profit_loss,
                "ending_value": projected_value,
                "forecast_price": forecast["price"],
                "direction": direction,
            },
            "returns_pct": (returns * 100).tolist(),
        }
    return results


def render_page(error: str | None = None):
    saved = (session.get("forecast_results") or session.get("one_day_forecast")) if DASHBOARD_DATA else None
    investment = session.get("investment", DEFAULT_INVESTMENT)
    results = calculate_var(investment, saved) if saved else {}
    return render_template(
        "index.html", data=DASHBOARD_DATA, data_error=DATA_ERROR,
        page_error=error, forecast=saved["adro"] if saved else None,
        forecast_usdidr=saved["adro_usdidr"] if saved else None, var_result=results,
        investment=investment, forecast_days=len(saved["adro"]) if saved else 1,
        max_forecast_days=MAX_FORECAST_DAYS,
        show_input=bool(error),
    )


@app.get("/")
def index():
    return render_page()


def _submit_prediction(investment_value: str | float, anchor: str):
    is_fetch = request.headers.get("X-Requested-With") == "fetch"
    try:
        investment = float(investment_value)
        if not np.isfinite(investment) or investment <= 0:
            raise ValueError("Nilai investasi harus lebih besar dari nol.")
        saved = session.get("forecast_results") or session.get("one_day_forecast") or {}
        default_days = len(saved.get("adro", [])) or 1
        try:
            days = int(request.form.get("forecast_days", default_days))
        except ValueError as exc:
            raise ValueError("Pilih horizon prediksi antara 1 dan 5 hari.") from exc
        if not 1 <= days <= MAX_FORECAST_DAYS:
            raise ValueError("Pilih horizon prediksi antara 1 dan 5 hari.")
        series = forecast_prices() if days == 1 else load_recursive_forecasts()
        results = {key: rows[:days] for key, rows in series.items()}
        risk = calculate_var(investment, results)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        if is_fetch:
            return jsonify(error=str(exc)), 400
        return render_page(str(exc)), 400

    session.pop("one_day_forecast", None)
    session["forecast_results"] = results
    session["investment"] = investment
    if is_fetch:
        return jsonify(forecast=results["adro"], forecast_usdidr=results["adro_usdidr"], var_result=risk,
                       forecast_days=days)
    return redirect(url_for("index", _anchor=anchor))


@app.post("/forecast")
def forecast():
    return _submit_prediction(session.get("investment", DEFAULT_INVESTMENT), "forecast")


@app.post("/var")
def var_calculate():
    return _submit_prediction(request.form.get("investment", DEFAULT_INVESTMENT), "investment-results")


if __name__ == "__main__":
    app.run(debug=True)
