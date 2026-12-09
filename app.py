import os
import json
import time
import sqlite3
import threading
from collections import deque
from datetime import datetime
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, redirect, url_for

try:
    from tensorflow.keras.models import load_model
except Exception:
    load_model = None

load_dotenv()

# ============================================================
# CONFIGURATION
# ============================================================

API_URL = os.getenv("API_URL", "").strip()
API_TIMEOUT = float(os.getenv("API_TIMEOUT", "10"))
DATABASE = os.getenv("DATABASE", "environmental.db")
MODEL_DIR = os.getenv("MODEL_DIR", "models")
COLLECTION_INTERVAL = max(
    1, float(os.getenv("COLLECTION_INTERVAL", "1"))
)

if not API_URL:
    raise RuntimeError("API_URL is not configured in .env")

app = Flask(__name__)

monitoring = False
monitor_thread = None
last_error = ""
last_api_data = None

monitor_lock = threading.Lock()
fetch_lock = threading.Lock()

weather_package = None
air_package = None
rain_package = None
hybrid_lstm = None
hybrid_package = None

rain_probability_history = deque(maxlen=5)
rain_warning_state = None

# Arduino rain threshold: ADC < 3000 means raining.
RAIN_THRESHOLD = 3000

# Match the ESP32 fan-control thresholds.
FAN_TEMPERATURE_THRESHOLD = 30.0
FAN_HUMIDITY_THRESHOLD = 73.0

FEATURES = [
    "Temperature",
    "Humidity",
    "Light",
    "Air",
    "Pressure",
    "Rain_Sensor",
    "Rain_Detected"
]

FORECAST_COLUMNS = [
    "temperature_forecast_15m",
    "humidity_forecast_15m",
    "temperature_forecast_30m",
    "humidity_forecast_30m",
    "temperature_forecast_60m",
    "humidity_forecast_60m"
]

# ============================================================
# DATABASE
# ============================================================

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS sensor_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    api_id TEXT,
    temperature REAL,
    humidity REAL,
    gas REAL,
    dust REAL,
    light REAL,
    pressure REAL,
    rain_value TEXT,
    rain_adc REAL,
    rain_status TEXT,
    rain_warning_5m TEXT,
    rain_probability_5m REAL,
    fan_recommendation TEXT,
    temperature_forecast_15m REAL,
    humidity_forecast_15m REAL,
    temperature_forecast_30m REAL,
    humidity_forecast_30m REAL,
    temperature_forecast_60m REAL,
    humidity_forecast_60m REAL,
    fan_status TEXT,
    pump_status TEXT,
    light_status TEXT,
    temperature_level TEXT,
    humidity_level TEXT,
    gas_level TEXT,
    weather_prediction TEXT,
    weather_confidence REAL,
    air_quality_prediction TEXT,
    air_quality_confidence REAL,
    weather_source TEXT,
    air_quality_source TEXT,
    system_timestamp TEXT,
    raw_api_data TEXT,
    extra_data TEXT
)
"""

DB_COLUMNS = {
    "api_id": "TEXT",
    "temperature": "REAL",
    "humidity": "REAL",
    "gas": "REAL",
    "dust": "REAL",
    "light": "REAL",
    "pressure": "REAL",
    "rain_value": "TEXT",
    "rain_adc": "REAL",
    "rain_status": "TEXT",
    "rain_warning_5m": "TEXT",
    "rain_probability_5m": "REAL",
    "fan_recommendation": "TEXT",
    "temperature_forecast_15m": "REAL",
    "humidity_forecast_15m": "REAL",
    "temperature_forecast_30m": "REAL",
    "humidity_forecast_30m": "REAL",
    "temperature_forecast_60m": "REAL",
    "humidity_forecast_60m": "REAL",
    "fan_status": "TEXT",
    "pump_status": "TEXT",
    "light_status": "TEXT",
    "temperature_level": "TEXT",
    "humidity_level": "TEXT",
    "gas_level": "TEXT",
    "weather_prediction": "TEXT",
    "weather_confidence": "REAL",
    "air_quality_prediction": "TEXT",
    "air_quality_confidence": "REAL",
    "weather_source": "TEXT",
    "air_quality_source": "TEXT",
    "system_timestamp": "TEXT",
    "raw_api_data": "TEXT",
    "extra_data": "TEXT"
}


def get_db():
    con = sqlite3.connect(
        DATABASE,
        timeout=30,
        check_same_thread=False
    )
    con.row_factory = sqlite3.Row
    return con


def initialize_database():
    con = get_db()
    con.execute("PRAGMA journal_mode=WAL")
    con.execute(CREATE_TABLE)

    existing = {
        row["name"]
        for row in con.execute(
            "PRAGMA table_info(sensor_records)"
        )
    }

    for column, kind in DB_COLUMNS.items():
        if column not in existing:
            con.execute(
                f"ALTER TABLE sensor_records "
                f"ADD COLUMN {column} {kind}"
            )

    con.commit()
    con.close()


# ============================================================
# GENERAL HELPERS
# ============================================================

def now_ist():
    return datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).strftime("%Y-%m-%d %H:%M:%S")


def safe_float(value, default=None):
    try:
        if value is None or str(value).strip() == "":
            return default

        number = float(value)

        if not np.isfinite(number):
            return default

        return number

    except (TypeError, ValueError, OverflowError):
        return default


def normalize_status(value, default="UNKNOWN"):
    if value is None or not str(value).strip():
        return default

    value = str(value).strip().upper()

    return {
        "1": "ON",
        "0": "OFF"
    }.get(value, value)


def temperature_level(value):
    return (
        "HIGH" if value > 27
        else "LOW" if value < 20
        else "NORMAL"
    )


def humidity_level(value):
    return (
        "HIGH" if value >= 70
        else "LOW" if value < 40
        else "NORMAL"
    )


def gas_level(value):
    return (
        "GOOD" if value <= 500
        else "MODERATE" if value <= 2500
        else "BAD"
    )


# ============================================================
# RAIN SENSOR CLASSIFICATION
# Same threshold as Arduino/ESP32.
# ============================================================

def model_adc(rain_adc, rain_status=None):
    if rain_adc is None:
        return None

    value = safe_float(rain_adc)

    if value is None or not 0 <= value <= 4095:
        return None

    return value


def get_rain_status(rain_adc):
    adc = model_adc(rain_adc)

    if adc is None:
        return "WAITING FOR SENSOR DATA"

    if adc < RAIN_THRESHOLD:
        return "RAINING"

    return "NO RAIN"


def get_initial_rain_warning(rain_adc):
    """Determine the live rain display before AI forecasting."""

    adc = model_adc(rain_adc)

    if adc is None:
        return "WAITING FOR SENSOR DATA"

    if adc < RAIN_THRESHOLD:
        return "RAIN DETECTED — RAIN CONTINUING"

    return "WAITING FOR AI RAIN FORECAST"


# ============================================================
# MODEL FEATURES
# ============================================================

def make_features(
    temperature,
    humidity,
    light,
    air,
    pressure,
    rain_adc,
    rain_status=None
):
    adc = model_adc(rain_adc)

    return {
        "Temperature": safe_float(temperature, 0.0),
        "Humidity": safe_float(humidity, 0.0),
        "Light": safe_float(light, 0.0),
        "Air": safe_float(air, 0.0),
        "Pressure": safe_float(pressure, 0.0),
        "Rain_Sensor": adc,
        "Rain_Detected": (
            int(adc < RAIN_THRESHOLD)
            if adc is not None else None
        )
    }


# ============================================================
# MODEL LOADING
# ============================================================

def load_ai_models():
    global weather_package, air_package, rain_package
    global hybrid_lstm, hybrid_package

    model_files = {
        "weather": "weather_rf.pkl",
        "air": "air_quality_rf.pkl",
        "rain": "rain_warning_xgb.pkl"
    }

    for name, filename in model_files.items():
        path = os.path.join(MODEL_DIR, filename)

        if not os.path.isfile(path):
            print(f"{filename}: NOT FOUND")
            continue

        try:
            package = joblib.load(path)

            if name == "weather":
                weather_package = package
            elif name == "air":
                air_package = package
            else:
                rain_package = package

            print(f"{filename}: LOADED")

        except Exception as exc:
            print(f"{filename}: LOAD ERROR: {exc}")

    lstm_path = os.path.join(
        MODEL_DIR, "environment_lstm.keras"
    )
    hybrid_path = os.path.join(
        MODEL_DIR, "hybrid_xgb_residual.pkl"
    )

    if load_model and os.path.isfile(lstm_path):
        try:
            hybrid_lstm = load_model(
                lstm_path,
                compile=False
            )
            print("environment_lstm.keras: LOADED")
        except Exception as exc:
            print("LSTM LOAD ERROR:", repr(exc))
    else:
        print("environment_lstm.keras: NOT FOUND")

    if os.path.isfile(hybrid_path):
        try:
            hybrid_package = joblib.load(hybrid_path)
            print("hybrid_xgb_residual.pkl: LOADED")
        except Exception as exc:
            print("HYBRID PACKAGE LOAD ERROR:", repr(exc))
    else:
        print("hybrid_xgb_residual.pkl: NOT FOUND")


def unpack_model(package):
    if package is None:
        return None, FEATURES

    if isinstance(package, dict):
        model = package.get("model", package)
        features = package.get("features", FEATURES)
        return model, list(features)

    return package, FEATURES


def classify(package, values):
    model, features = unpack_model(package)

    if model is None:
        return "UNAVAILABLE", None

    try:
        X = pd.DataFrame(
            [{
                feature: values.get(feature)
                for feature in features
            }],
            columns=features
        )

        if X.isnull().any().any():
            return "WAITING FOR VALID SENSOR DATA", None

        prediction = model.predict(X)[0]
        confidence = None

        if hasattr(model, "predict_proba"):
            confidence = float(
                np.max(model.predict_proba(X)[0]) * 100
            )

        return str(prediction), confidence

    except Exception as exc:
        print("CLASSIFICATION ERROR:", repr(exc))
        return "UNAVAILABLE", None


# ============================================================
# AI RAIN WARNING STABILIZATION
# Used only when the live sensor does not detect rain.
# ============================================================

def stable_rain_warning(probability):
    global rain_warning_state

    if probability is None or not np.isfinite(probability):
        return "WAITING FOR VALID SENSOR DATA", None

    probability = min(1.0, max(0.0, float(probability)))
    rain_probability_history.append(probability)

    smoothed = float(np.mean(rain_probability_history))

    if rain_warning_state is None:
        if len(rain_probability_history) < 3:
            return "COLLECTING RAIN PREDICTIONS", smoothed

        if smoothed >= 0.60:
            rain_warning_state = "RAIN LIKELY WITHIN 5 MIN"
        elif smoothed <= 0.40:
            rain_warning_state = "NO RAIN WARNING"
        else:
            return "RAIN PROBABILITY UNCERTAIN", smoothed

    elif rain_warning_state == "RAIN LIKELY WITHIN 5 MIN":
        if smoothed <= 0.40:
            rain_warning_state = "NO RAIN WARNING"

    elif rain_warning_state == "NO RAIN WARNING":
        if smoothed >= 0.60:
            rain_warning_state = "RAIN LIKELY WITHIN 5 MIN"

    return rain_warning_state, smoothed


# ============================================================
# HYBRID TEMPERATURE/HUMIDITY FORECAST
# ============================================================

def calculate_forecast():
    if hybrid_lstm is None or not hybrid_package:
        return None

    con = None

    try:
        window = int(
            hybrid_package.get("sequence_length", 30)
        )

        features = list(
            hybrid_package.get("features", FEATURES)
        )

        x_scaler = hybrid_package["x_scaler"]
        y_scaler = hybrid_package["y_scaler"]
        residual_models = hybrid_package["residual_models"]

        con = get_db()

        rows = con.execute(
            """
            SELECT temperature, humidity, light, gas, pressure,
                   rain_adc, rain_status, fan_status
            FROM sensor_records
            ORDER BY id DESC
            LIMIT ?
            """,
            (window,)
        ).fetchall()

        con.close()
        con = None

        if len(rows) < window:
            print(
                f"Forecast waiting: {len(rows)}/{window} "
                "historical records."
            )
            return None

        values = []

        # Convert newest-first database records to chronological order.
        for row in reversed(rows):
            values.append(
                make_features(
                    row["temperature"],
                    row["humidity"],
                    row["light"],
                    row["gas"],
                    row["pressure"],
                    row["rain_adc"],
                    row["rain_status"]
                )
            )

        frame = pd.DataFrame(values)

        if any(feature not in frame.columns for feature in features):
            raise ValueError(
                "Hybrid model feature names do not match input features."
            )

        model_frame = frame[features].apply(
            pd.to_numeric,
            errors="coerce"
        )

        if model_frame.isnull().any().any():
            print(
                "Forecast waiting: historical sensor data "
                "contains missing or invalid model features."
            )
            return None

        raw = model_frame.astype("float32").values
        scaled = x_scaler.transform(raw).astype("float32")

        base_scaled = hybrid_lstm.predict(
            scaled[np.newaxis, :, :],
            verbose=0
        )

        base = y_scaler.inverse_transform(base_scaled)[0]
        last = model_frame.iloc[[-1]]

        if len(residual_models) < 6:
            raise ValueError(
                "Six residual models are required for "
                "T15, T30, T60, H15, H30 and H60."
            )

        corrected = []

        for i in range(6):
            residual = residual_models[i].predict(last)[0]
            corrected.append(float(base[i] + residual))

        result = {
            "temperature_forecast_15m": corrected[0],
            "temperature_forecast_30m": corrected[1],
            "temperature_forecast_60m": corrected[2],
            "humidity_forecast_15m": corrected[3],
            "humidity_forecast_30m": corrected[4],
            "humidity_forecast_60m": corrected[5]
        }

        # ----------------------------------------------------
        # RAIN: SENSOR STATUS TAKES PRIORITY
        # ----------------------------------------------------

        rain_adc = model_adc(values[-1]["Rain_Sensor"])

        if rain_adc is None:
            result["rain_probability_5m"] = None
            result["rain_warning_5m"] = (
                "WAITING FOR SENSOR DATA"
            )

        elif rain_adc < RAIN_THRESHOLD:
            # Current sensor detects rain. Do not allow the
            # AI forecast to replace this with NO RAIN WARNING.
            result["rain_probability_5m"] = None
            result["rain_warning_5m"] = (
                "RAIN DETECTED — RAIN CONTINUING"
            )

        elif rain_package is None:
            result["rain_probability_5m"] = None
            result["rain_warning_5m"] = "MODEL UNAVAILABLE"

        else:
            rain_model, rain_features = unpack_model(
                rain_package
            )

            if not hasattr(rain_model, "predict_proba"):
                result["rain_probability_5m"] = None
                result["rain_warning_5m"] = "MODEL NOT CALIBRATED"

            else:
                rain_input = dict(values[-1])
                rain_input["Rain_Sensor"] = rain_adc
                rain_input["Rain_Detected"] = 0

                X_rain = pd.DataFrame(
                    [{
                        feature: rain_input.get(feature)
                        for feature in rain_features
                    }],
                    columns=rain_features
                )

                if X_rain.isnull().any().any():
                    result["rain_probability_5m"] = None
                    result["rain_warning_5m"] = (
                        "WAITING FOR VALID SENSOR DATA"
                    )

                else:
                    probabilities = rain_model.predict_proba(
                        X_rain
                    )[0]

                    classes = list(rain_model.classes_)

                    positive_labels = {
                        "1", "RAIN", "RAINING", "YES", "TRUE"
                    }

                    indexes = [
                        i for i, label in enumerate(classes)
                        if str(label).strip().upper()
                        in positive_labels
                    ]

                    if not indexes:
                        result["rain_probability_5m"] = None
                        result["rain_warning_5m"] = (
                            "MODEL LABEL ERROR"
                        )
                    else:
                        probability = float(
                            probabilities[indexes[0]]
                        )

                        warning, smoothed = stable_rain_warning(
                            probability
                        )

                        result["rain_probability_5m"] = smoothed
                        result["rain_warning_5m"] = warning

        # ----------------------------------------------------
        # FAN RECOMMENDATION
        # ----------------------------------------------------

        # rows[0] is the latest database record.
        current_fan_status = normalize_status(
            rows[0]["fan_status"],
            "UNKNOWN"
        )

        forecast_hot = (
            result["temperature_forecast_15m"]
            > FAN_TEMPERATURE_THRESHOLD
            or
            result["humidity_forecast_15m"]
            > FAN_HUMIDITY_THRESHOLD
        )

        if current_fan_status == "ON":
            result["fan_recommendation"] = "FAN REQUIRED — ON"

        elif forecast_hot:
            result["fan_recommendation"] = "FAN REQUIRED — ON"

        elif current_fan_status == "OFF":
            result["fan_recommendation"] = (
                "FAN NOT REQUIRED — OFF"
            )

        else:
            result["fan_recommendation"] = (
                "WAITING FOR FAN STATUS"
            )

        return result

    except Exception as exc:
        print("FORECAST ERROR:", repr(exc))
        return None

    finally:
        if con is not None:
            con.close()


# ============================================================
# API FETCH
# ============================================================

def fetch_api_data():
    global last_api_data, last_error

    try:
        response = requests.get(
            API_URL,
            timeout=API_TIMEOUT
        )
        response.raise_for_status()

        payload = response.json()

        if not isinstance(payload, dict):
            raise ValueError("API response must be a JSON object.")

        if payload.get("status") != "success":
            raise ValueError("API did not return status=success.")

        data = payload.get("data")

        if not isinstance(data, dict):
            raise ValueError("API data object is missing.")

        last_api_data = data
        last_error = ""

        return data

    except Exception as exc:
        last_error = f"API error: {exc}"
        print(last_error)
        return None


# ============================================================
# SAVE SENSOR DATA TO SQLITE
# ============================================================

def store_api_record(api):
    global last_error

    temperature = safe_float(api.get("temperature"))
    humidity = safe_float(api.get("humidity"))
    air = safe_float(api.get("airqulity"))
    dust = safe_float(api.get("dust"))
    light = safe_float(api.get("light"))
    pressure = safe_float(api.get("pressure"))

    # Rain ADC comes directly from the API.
    rain_value = api.get("rain")
    rain_adc = model_adc(rain_value)
    rain_status = get_rain_status(rain_adc)

    # Live rain message is assigned immediately.
    rain_warning = get_initial_rain_warning(rain_adc)

    fan = normalize_status(api.get("fanstatus"))
    pump = normalize_status(api.get("pumpstatus"))

    if fan == "ON":
        fan_recommendation = "FAN REQUIRED — ON"
    elif fan == "OFF":
        fan_recommendation = "FAN NOT REQUIRED — OFF"
    else:
        fan_recommendation = "WAITING FOR FAN STATUS"

    values = make_features(
        temperature,
        humidity,
        light,
        air,
        pressure,
        rain_adc,
        rain_status
    )

    weather, weather_conf = classify(
        weather_package, values
    )
    air_quality, air_conf = classify(
        air_package, values
    )

    excluded = {
        "id", "temperature", "humidity", "moisture",
        "dust", "airqulity", "light", "pressure",
        "rain", "rain_status", "fanstatus",
        "pumpstatus", "created_at"
    }

    extra = {
        key: value
        for key, value in api.items()
        if key not in excluded
    }

    con = get_db()
    cur = con.cursor()

    previous = con.execute(
        """
        SELECT *
        FROM sensor_records
        ORDER BY id DESC
        LIMIT 1
        """
    ).fetchone()

    old_forecasts = {}

    if previous:
        for column in FORECAST_COLUMNS:
            old_forecasts[column] = previous[column]

    columns = [
        "api_id", "temperature", "humidity", "gas", "dust",
        "light", "pressure", "rain_value", "rain_adc",
        "rain_status", "rain_warning_5m", "rain_probability_5m",
        "fan_recommendation", "temperature_forecast_15m",
        "humidity_forecast_15m", "temperature_forecast_30m",
        "humidity_forecast_30m", "temperature_forecast_60m",
        "humidity_forecast_60m", "fan_status", "pump_status",
        "light_status", "temperature_level", "humidity_level",
        "gas_level", "weather_prediction", "weather_confidence",
        "air_quality_prediction", "air_quality_confidence",
        "weather_source", "air_quality_source", "system_timestamp",
        "raw_api_data", "extra_data"
    ]

    record = {
        "api_id": str(api.get("id", "")),
        "temperature": temperature,
        "humidity": humidity,
        "gas": air,
        "dust": dust,
        "light": light,
        "pressure": pressure,
        "rain_value": (
            str(rain_value) if rain_value is not None else None
        ),
        "rain_adc": rain_adc,
        "rain_status": rain_status,
        "rain_warning_5m": rain_warning,
        "rain_probability_5m": None,
        "fan_recommendation": fan_recommendation,
        "temperature_forecast_15m": old_forecasts.get(
            "temperature_forecast_15m"
        ),
        "humidity_forecast_15m": old_forecasts.get(
            "humidity_forecast_15m"
        ),
        "temperature_forecast_30m": old_forecasts.get(
            "temperature_forecast_30m"
        ),
        "humidity_forecast_30m": old_forecasts.get(
            "humidity_forecast_30m"
        ),
        "temperature_forecast_60m": old_forecasts.get(
            "temperature_forecast_60m"
        ),
        "humidity_forecast_60m": old_forecasts.get(
            "humidity_forecast_60m"
        ),
        "fan_status": fan,
        "pump_status": pump,
        "light_status": (
            "BRIGHT"
            if light is not None and light < 2000
            else "DARK"
        ),
        "temperature_level": (
            temperature_level(temperature)
            if temperature is not None else "UNKNOWN"
        ),
        "humidity_level": (
            humidity_level(humidity)
            if humidity is not None else "UNKNOWN"
        ),
        "gas_level": (
            gas_level(air)
            if air is not None else "UNKNOWN"
        ),
        "weather_prediction": weather,
        "weather_confidence": weather_conf,
        "air_quality_prediction": air_quality,
        "air_quality_confidence": air_conf,
        "weather_source": "Random Forest",
        "air_quality_source": "Random Forest",
        "system_timestamp": now_ist(),
        "raw_api_data": json.dumps(api, ensure_ascii=False),
        "extra_data": json.dumps(extra, ensure_ascii=False)
    }

    placeholders = ",".join("?" for _ in columns)

    cur.execute(
        f"""
        INSERT INTO sensor_records ({",".join(columns)})
        VALUES ({placeholders})
        """,
        tuple(record[column] for column in columns)
    )

    record_id = cur.lastrowid
    con.commit()
    con.close()

    # Compute forecasts after saving the current sensor record.
    forecast = calculate_forecast()

    if forecast is not None:
        con = get_db()

        con.execute(
            """
            UPDATE sensor_records SET
                rain_warning_5m=?,
                rain_probability_5m=?,
                fan_recommendation=?,
                temperature_forecast_15m=?,
                humidity_forecast_15m=?,
                temperature_forecast_30m=?,
                humidity_forecast_30m=?,
                temperature_forecast_60m=?,
                humidity_forecast_60m=?
            WHERE id=?
            """,
            (
                forecast.get("rain_warning_5m"),
                forecast.get("rain_probability_5m"),
                forecast.get("fan_recommendation"),
                forecast.get("temperature_forecast_15m"),
                forecast.get("humidity_forecast_15m"),
                forecast.get("temperature_forecast_30m"),
                forecast.get("humidity_forecast_30m"),
                forecast.get("temperature_forecast_60m"),
                forecast.get("humidity_forecast_60m"),
                record_id
            )
        )

        con.commit()
        con.close()

    print(
        f"Saved #{record_id} | "
        f"T={temperature} | RH={humidity} | "
        f"Rain ADC={rain_adc} | Rain status={rain_status} | "
        f"Fan={fan} | Recommendation={fan_recommendation}"
    )

    return record_id


# ============================================================
# MONITORING LOOP
# ============================================================

def monitoring_loop():
    global monitoring, last_error

    print(
        "Monitoring started. "
        f"Target interval: {COLLECTION_INTERVAL} second(s)."
    )

    while monitoring:
        started = time.monotonic()

        with fetch_lock:
            data = fetch_api_data()

            if data is not None:
                try:
                    store_api_record(data)
                except Exception as exc:
                    last_error = f"Database/prediction error: {exc}"
                    print(last_error)

        elapsed = time.monotonic() - started
        wait_seconds = max(
            0,
            COLLECTION_INTERVAL - elapsed
        )

        end_time = time.monotonic() + wait_seconds

        while monitoring and time.monotonic() < end_time:
            time.sleep(
                min(
                    0.1,
                    max(0, end_time - time.monotonic())
                )
            )

    print("Monitoring stopped.")


# ============================================================
# DASHBOARD DATA
# ============================================================

def read_dashboard_data():
    con = get_db()

    latest = con.execute(
        """
        SELECT *
        FROM sensor_records
        ORDER BY id DESC
        LIMIT 1
        """
    ).fetchone()

    history = con.execute(
        """
        SELECT *
        FROM sensor_records
        ORDER BY id DESC
        LIMIT 30
        """
    ).fetchall()

    con.close()

    return (
        dict(latest) if latest else None,
        [dict(row) for row in history[::-1]]
    )


# ============================================================
# FLASK ROUTES
# ============================================================

@app.route("/")
def index():
    latest, chart_records = read_dashboard_data()

    return render_template(
        "index.html",
        latest=latest,
        records=chart_records[::-1][:10],
        chart_records=chart_records,
        monitoring=monitoring,
        last_error=last_error
    )


@app.route("/database")
def database_page():
    con = get_db()

    records = con.execute(
        """
        SELECT *
        FROM sensor_records
        ORDER BY id DESC
        """
    ).fetchall()

    con.close()

    return render_template(
        "database.html",
        records=records,
        monitoring=monitoring
    )


@app.route("/start")
def start():
    global monitoring, monitor_thread

    with monitor_lock:
        if not monitoring:
            monitoring = True

            monitor_thread = threading.Thread(
                target=monitoring_loop,
                daemon=True
            )
            monitor_thread.start()

    return redirect(url_for("index"))


@app.route("/stop")
def stop():
    global monitoring
    monitoring = False

    return redirect(url_for("index"))


@app.route("/fetch-now")
def fetch_now():
    global last_error

    with fetch_lock:
        data = fetch_api_data()

        if data is not None:
            try:
                store_api_record(data)
            except Exception as exc:
                last_error = f"Database/prediction error: {exc}"
                print(last_error)

    return redirect(url_for("index"))


@app.route("/api/status")
def api_status():
    latest, _ = read_dashboard_data()

    return jsonify({
        "success": True,
        "monitoring": monitoring,
        "last_error": last_error,
        "latest": latest
    })


@app.route("/api/chart-data")
def api_chart_data():
    _, records = read_dashboard_data()

    return jsonify({
        "success": True,
        "records": records
    })


@app.route("/api/records")
def api_records():
    con = get_db()

    records = con.execute(
        """
        SELECT *
        FROM sensor_records
        ORDER BY id DESC
        LIMIT 10
        """
    ).fetchall()

    con.close()

    return jsonify({
        "success": True,
        "records": [dict(row) for row in records]
    })


@app.route("/delete-database", methods=["POST"])
def delete_database():
    con = get_db()
    con.execute("DELETE FROM sensor_records")
    con.commit()
    con.close()

    # Clear prediction history after deleting records.
    rain_probability_history.clear()

    global rain_warning_state
    rain_warning_state = None

    return redirect(url_for("database_page"))


# ============================================================
# START APPLICATION
# ============================================================

if __name__ == "__main__":
    initialize_database()
    load_ai_models()

    print("Dashboard: http://127.0.0.1:5000/")
    print("Database:  http://127.0.0.1:5000/database")
    print(f"Rain threshold: ADC < {RAIN_THRESHOLD} = RAINING")
    print(
        "Fan thresholds: temperature > "
        f"{FAN_TEMPERATURE_THRESHOLD}°C OR humidity > "
        f"{FAN_HUMIDITY_THRESHOLD}%"
    )

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        threaded=True
    )