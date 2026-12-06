#
# Filename......: WeatherAPI.py
# Project.......: Weather Station Edge AI FastAPI
# Language......: Python 3
# Tools.........: Thonny IDE
# Run on the....: Laptop
# Class.........: ITAI 2376 Deep Learning A.I.
# Semester......: Fall 2026
# Class Type....: Face-To-Face
# Instructor....: Viswanatha Rao
# Student.......: Olis Bahari
# Version.......: V1.2
# Date Written..: 11/23/2026
# Date Modified.: 12/05/2026
# Documentation.: See Design Document
#

from contextlib import asynccontextmanager, closing
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from http.client import HTTPException as HTTPClientError
from pathlib import Path
from urllib.request import urlopen

import asyncio
import json
import logging
import os
import sqlite3

# Network configuration
LOCAL_HOST_IP = "127.0.0.1"
#WEATHER_ESP32_IP = "192.168.11.110"
WEATHER_ESP32_IP = "192.168.137.66"


# Port configuration
FASTAPI_PORT = 8000
ESP32_PORT = 80

# URL configuration
FASTAPI_URL = f"http://{LOCAL_HOST_IP}:{FASTAPI_PORT}"
ESP32_URL = f"http://{WEATHER_ESP32_IP}:{ESP32_PORT}"

# ESP32 API endpoints
SENSORS_URL = f"{ESP32_URL}/api/sensors"
STATUS_URL = f"{ESP32_URL}/api/status"
LED_URL = f"{ESP32_URL}/api/led"


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "weather.sqlite3"
DASHBOARD = ROOT / "dashboard.html"
ESP32_IP = os.getenv("WEATHER_ESP32_IP", WEATHER_ESP32_IP)
HOST = os.getenv("WEATHER_HOST", LOCAL_HOST_IP)   # "0.0.0.0" to allow other devices
SENSORS = ("DHT22",)
VALUE_FIELDS = ("temperature_c", "temperature_f", "humidity_pct")

POLL_SECONDS = 2
STALE_SECONDS = 15
MAX_RESPONSE_BYTES = 4096
MAX_HISTORY_SAMPLES = 200

COLUMNS = ("sample_id, sensor, received_utc, "
           "temperature_c, temperature_f, humidity_pct, error")



#
# init_db()
# Create the readings table. A V1.0 database (primary key on
# sample_id + sensor) is migrated to the V1.1 layout with its rows kept.
#
# isolation_level=None turns off Python's implicit transactions, so the
# explicit BEGIN/COMMIT covers every statement, including ALTER, CREATE
# and DROP. If anything fails, ROLLBACK leaves the database as it was.
#
def init_db():
    with closing(sqlite3.connect(DB_PATH, isolation_level=None)) as db:
        db.execute("BEGIN IMMEDIATE")
        try:
            existing = [row[1] for row in db.execute("PRAGMA table_info(readings)")]
            migrate = bool(existing) and "id" not in existing
            if migrate:
                db.execute("ALTER TABLE readings RENAME TO readings_v1")

            db.execute("""
                CREATE TABLE IF NOT EXISTS readings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sample_id TEXT, sensor TEXT, received_utc TEXT,
                    temperature_c REAL, temperature_f REAL, humidity_pct REAL,
                    error TEXT
                )
            """)

            if migrate:
                db.execute(f"""
                    INSERT INTO readings ({COLUMNS})
                    SELECT {COLUMNS} FROM readings_v1 ORDER BY rowid
                """)
                db.execute("DROP TABLE readings_v1")
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise

    if migrate:
        logging.info("Migrated V1.0 readings table to V1.1 layout")



#
# load_tracker()
# Return the tracker for the newest saved sample, so the first poll
# after a restart doesn't save it again and its age is kept.
# Returns {} if the table is empty or the timestamp can't be read.
#
def load_tracker():
    with closing(sqlite3.connect(DB_PATH)) as db:
        row = db.execute("""
            SELECT sample_id, received_utc FROM readings ORDER BY id DESC LIMIT 1
        """).fetchone()
    if not row or not row[0] or not row[1]:
        return {}
    try:
        first_seen = datetime.fromisoformat(row[1])
    except ValueError:
        return {}
    if first_seen.tzinfo is None:
        first_seen = first_seen.replace(tzinfo=timezone.utc)
    return {"sample_id": row[0], "first_seen": first_seen}



#
# read_board()
# Fetch one sample from the ESP32. Raises OSError if the board is
# unreachable or the HTTP exchange breaks, and ValueError if the reply
# is too large, isn't JSON, or isn't a JSON object.
#
def read_board():
    try:
        with urlopen(f"http://{ESP32_IP}/api/readings", timeout=3) as response:
            body = response.read(MAX_RESPONSE_BYTES + 1)
    except HTTPClientError as exc:
        raise OSError(f"bad HTTP response: {exc!r}") from exc

    if len(body) > MAX_RESPONSE_BYTES:
        raise ValueError(f"response larger than {MAX_RESPONSE_BYTES} bytes")

    sample = json.loads(body)
    if not isinstance(sample, dict):
        raise ValueError(f"expected a JSON object, got {type(sample).__name__}")
    return sample



#
# check_reading(name, reading)
# Raise TypeError unless every value field is a number or null.
# (bool is excluded because Python treats True/False as integers.)
#
def check_reading(name, reading):
    for field in VALUE_FIELDS:
        value = reading.get(field)
        if value is not None and (isinstance(value, bool)
                                  or not isinstance(value, (int, float))):
            raise TypeError(f"{name}.{field} should be a number or null, got {value!r}")



#
# store_sample(sample, tracker)
# Save a new sample to SQLite and return the status dict for /api/latest.
#
# tracker remembers the last sample_id seen and when it first arrived.
# A sample is written only when its sample_id differs from the previous
# one, so the 2-second poll doesn't duplicate rows, and an ID the board
# reuses after a reboot is still saved. If the ESP32 keeps returning the
# same sample_id, its first-seen time stops moving and it is reported as
# stale. Missing values from a failed sensor are stored as NULL.
#
def store_sample(sample, tracker):
    if not sample.get("sample_id"):
        return {"online": True, "message": "Waiting for the first sample", "sensors": {}}

    sample_id = str(sample["sample_id"])
    sensors = sample["sensors"]
    if not isinstance(sensors, dict):
        raise TypeError(f"'sensors' should be an object, got {type(sensors).__name__}")

    now = datetime.now(timezone.utc)

    if sample_id != tracker.get("sample_id"):
        received = now.isoformat(timespec="seconds")
        rows = []
        for name in SENSORS:
            reading = sensors.get(name) or {}
            if not isinstance(reading, dict):
                raise TypeError(f"reading for {name} should be an object")
            check_reading(name, reading)
            rows.append((sample_id, name, received,
                         reading.get("temperature_c"), reading.get("temperature_f"),
                         reading.get("humidity_pct"), reading.get("error")))

        with closing(sqlite3.connect(DB_PATH)) as db, db:
            db.executemany(f"""
                INSERT INTO readings ({COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, rows)

        # Only update after a successful write, so a failed save retries.
        tracker["sample_id"] = sample_id
        tracker["first_seen"] = now

    first_seen = tracker["first_seen"]
    age = (now - first_seen).total_seconds()
    return {"online": True,
            "message": "Live" if age < STALE_SECONDS else "Sample is stale",
            "received_utc": first_seen.isoformat(timespec="seconds"),
            "sensors": sensors}



#
# ErrorLog
# Logs a problem the first time it happens, and once more when it clears,
# instead of every poll. Call failed(key) inside an except block; it
# returns True when key is new, so the caller logs the traceback then.
#
class ErrorLog:
    def __init__(self):
        self.current = None

    def failed(self, key):
        new = key != self.current
        self.current = key
        return new

    def ok(self):
        if self.current is not None:
            logging.info("Recovered from: %s", self.current)
            self.current = None



#
# collect(app)
# Background loop: poll the board, store the sample, publish the status.
# Known failures get a specific message; anything else is logged and the
# loop keeps running. (Task cancellation at shutdown is a BaseException,
# so it still stops the loop.)
#
async def collect(app):
    errors = ErrorLog()
    try:
        tracker = await asyncio.to_thread(load_tracker)
    except sqlite3.Error:
        logging.exception("Could not read the last saved sample")
        tracker = {}

    while True:
        try:
            try:
                sample = await asyncio.to_thread(read_board)
            except (OSError, ValueError) as exc:
                if errors.failed(f"ESP32 unreachable: {exc}"):
                    logging.warning("ESP32 unreachable: %s", exc)
                app.state.latest = {"online": False,
                                    "message": f"ESP32 unreachable ({exc})", "sensors": {}}
            else:
                try:
                    app.state.latest = await asyncio.to_thread(store_sample, sample, tracker)
                    errors.ok()
                except sqlite3.Error as exc:
                    if errors.failed(f"SQLite write failed: {exc}"):
                        logging.exception("SQLite write failed")
                    sensors = sample.get("sensors")
                    app.state.latest = {"online": True, "message": "Live (not saved)",
                                        "sensors": sensors if isinstance(sensors, dict) else {}}
                except (KeyError, TypeError) as exc:
                    if errors.failed(f"Unexpected data: {exc!r}"):
                        logging.exception("Unexpected data from ESP32: %r", sample)
                    app.state.latest = {"online": True,
                                        "message": "Unexpected data from ESP32", "sensors": {}}
        except Exception as exc:
            if errors.failed(f"Collector error: {exc!r}"):
                logging.exception("Unexpected error in collector")
            app.state.latest = {"online": False,
                                "message": "Collector error (see log)", "sensors": {}}
        await asyncio.sleep(POLL_SECONDS)



#
# lifespan(app)
#
@asynccontextmanager
async def lifespan(app):
    init_db()
    if not DASHBOARD.is_file():
        logging.warning("%s not found; / will return 404", DASHBOARD)
    app.state.latest = {"online": False, "message": "Waiting for ESP32", "sensors": {}}
    task = asyncio.create_task(collect(app))
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


app = FastAPI(lifespan=lifespan)


@app.get("/")
def dashboard():
    if not DASHBOARD.is_file():
        raise HTTPException(status_code=404, detail=f"{DASHBOARD.name} not found")
    return FileResponse(DASHBOARD)



@app.get("/api/latest")
async def latest():
    return app.state.latest



#
# /api/history?limit=N
# Returns the rows of the last N samples, newest first. A sample is the
# set of rows written together (same sample_id and received_utc), so the
# count is right even for V1.0 samples that logged two sensors.
# N is clamped to 1..MAX_HISTORY_SAMPLES.
#
@app.get("/api/history")
def history(limit: int = 20):
    samples = max(1, min(limit, MAX_HISTORY_SAMPLES))
    with closing(sqlite3.connect(DB_PATH)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("""
            SELECT r.* FROM readings AS r
            JOIN (SELECT sample_id, received_utc, MAX(id) AS last_id
                  FROM readings
                  GROUP BY sample_id, received_utc
                  ORDER BY last_id DESC
                  LIMIT ?) AS s
              ON r.sample_id IS s.sample_id AND r.received_utc IS s.received_utc
            ORDER BY r.id DESC
        """, (samples,)).fetchall()
    return [dict(row) for row in rows]



#
# Lets Thonny's Run button start the server.
#
if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host=HOST, port=FASTAPI_PORT)