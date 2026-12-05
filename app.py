# ------------------------------------------------------------------------------
# app.py - Paani Pahra API (PostgreSQL / Neon), schema v2
#
# Roles (set in API_KEYS as name:role:sha256hash,...):
#   device   IoT controllers and cameras. Send readings by cooler/tank CODE.
#   predict  The water prediction service. Writes forecasts only.
#   admin    The dashboard administrator. Controls, details, alarms, maintenance.
#   Public GET routes need no key.
#
# Start command on Render:  gunicorn -w 1 --threads 4 app:app
# ------------------------------------------------------------------------------
import hashlib
import os
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from functools import wraps
from zoneinfo import ZoneInfo

import psycopg2
import psycopg2.extras
from flask import Flask, jsonify, request, g
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

IST = ZoneInfo("Asia/Kolkata")

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 8192

# ---------- Configuration (environment variables on Render) ----------
# DATABASE_URL     Neon connection string, must include ?sslmode=require
# API_KEYS         name:role:sha256hash,...
# ALLOWED_ORIGINS  comma-separated website addresses allowed to call the API from a browser
DATABASE_URL = os.environ.get('DATABASE_URL')
if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL environment variable is not set")

ALLOWED_ORIGINS = [o.strip() for o in os.environ.get('ALLOWED_ORIGINS', '').split(',') if o.strip()]
if not ALLOWED_ORIGINS:
    print("WARNING: ALLOWED_ORIGINS is not set. Browsers (the dashboard) will be blocked.")

ROLES = ('device', 'predict', 'admin')


def parse_keys(raw):
    keys = {}
    for entry in raw.split(','):
        parts = entry.strip().split(':')
        if len(parts) != 3:
            continue
        name, role, digest = parts
        if role in ROLES:
            keys[digest.lower()] = {'name': name, 'role': role}
    return keys


API_KEYS = parse_keys(os.environ.get('API_KEYS', ''))
CORS(app, resources={r"/api/*": {"origins": ALLOWED_ORIGINS}})


def hash_key(raw_key):
    return hashlib.sha256(raw_key.encode()).hexdigest()


def rate_key():
    sent = request.headers.get('X-API-Key', '')
    return hash_key(sent) if sent else get_remote_address()


limiter = Limiter(rate_key, app=app, default_limits=["120 per minute"], storage_uri="memory://")
READ_LIMIT = "600 per minute"   # open pages refresh often; many pages share one school IP


class ApiError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.message = message
        self.status = status


def error(message, status):
    return jsonify({"error": message}), status


@app.errorhandler(ApiError)
def handle_api_error(e):
    return error(e.message, e.status)


def require_role(*roles):
    """401 = unknown key, 403 = key without the needed role."""
    def decorator(f):
        @wraps(f)
        def wrapper(*args, **kwargs):
            if not API_KEYS:
                return error("Service not configured", 503)
            sent = request.headers.get('X-API-Key', '')
            client = API_KEYS.get(hash_key(sent)) if sent else None
            if client is None:
                return error("Unauthorized", 401)
            if client['role'] not in roles:
                return error("This key is not allowed to use this route", 403)
            g.client = client['name']
            return f(*args, **kwargs)
        return wrapper
    return decorator


# ---------- Database ----------
def get_db():
    if 'db' not in g:
        g.db = psycopg2.connect(DATABASE_URL)
    return g.db


@app.teardown_appcontext
def close_db(exc):
    db = g.pop('db', None)
    if db is not None:
        db.close()


def jsonable(value):
    """Turns Decimal and date/time values into JSON-safe values."""
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [jsonable(v) for v in value]
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def query_all(sql, params=()):
    with get_db().cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, params)
        return [jsonable(r) for r in cur.fetchall()]


def query_one(sql, params=()):
    rows = query_all(sql, params)
    return rows[0] if rows else None


def run(sql, params=()):
    """Runs a write (INSERT/UPDATE/SELECT function) and commits. Returns the first row, if any."""
    db = get_db()
    with db.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, params)
        row = cur.fetchone() if cur.description else None
    db.commit()
    return jsonable(row) if row else None


@app.errorhandler(psycopg2.Error)
def handle_database_error(e):
    try:
        get_db().rollback()
    except Exception:
        pass
    code = getattr(e, 'pgcode', None)
    message = getattr(getattr(e, 'diag', None), 'message_primary', None) or "Database error"
    if code == 'P0001':                       # RAISE EXCEPTION in our functions
        return error(message, 400)
    if code == '23505':
        return error("Already exists", 409)
    if code in ('23503', '23514', '23502', '22023', '22P02', '22007', '22008'):
        return error("Invalid data: " + message, 400)
    app.logger.exception("Database error")
    return error("Database error", 500)


# ---------- Input helpers ----------
def body():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise ApiError("Body must be a JSON object")
    return payload


def number(name, value, low=None, high=None, required=True):
    if value is None or (isinstance(value, str) and value.strip() == ""):
        if required:
            raise ApiError(f"{name} is required")
        return None
    if isinstance(value, bool):
        raise ApiError(f"{name} must be a number")
    try:
        d = Decimal(str(value))
    except InvalidOperation:
        raise ApiError(f"{name} must be a number")
    if not d.is_finite():
        raise ApiError(f"{name} must be a number")
    if (low is not None and d < low) or (high is not None and d > high):
        raise ApiError(f"{name} must be between {low} and {high}")
    return d


def text(payload, name, required=True):
    value = payload.get(name)
    s = str(value).strip() if value is not None else ""
    if required and not s:
        raise ApiError(f"{name} is required")
    return s or None


def to_bool(name, value):
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ('true', '1', 'yes'):
        return True
    if s in ('false', '0', 'no'):
        return False
    raise ApiError(f"{name} must be true or false")


def to_date(name, value):
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return datetime.now(IST).date()
    try:
        return date.fromisoformat(str(value).strip())
    except ValueError:
        raise ApiError(f"{name} must be a date like 2026-12-06")


def hours_param(default=24, max_hours=168):
    try:
        hours = int(request.args.get('hours', default))
    except ValueError:
        raise ApiError("hours must be a whole number")
    hours = max(1, min(hours, max_hours))
    end = datetime.now(timezone.utc)
    return end - timedelta(hours=hours), end


def site_id_param():
    raw = request.args.get('site_id')
    if raw is not None:
        try:
            return int(raw)
        except ValueError:
            raise ApiError("site_id must be a whole number")
    row = query_one("SELECT site_id FROM sites ORDER BY site_id LIMIT 1")
    if row is None:
        raise ApiError("No site configured", 404)
    return row['site_id']


def cooler_or_404(code):
    row = query_one("SELECT cooler_id, location_id FROM coolers WHERE cooler_code = %s", (code,))
    if row is None:
        raise ApiError("Cooler not found", 404)
    return row


def tank_or_404(code):
    row = query_one("SELECT tank_id, site_id FROM tanks WHERE tank_code = %s", (code,))
    if row is None:
        raise ApiError("Tank not found", 404)
    return row


# ---------- Converting view rows to API JSON ----------
def cooler_json(r):
    return {
        "id": r["cooler_code"],
        "title": r["location_name"],
        "wing": r["wing_name"],
        "floor": r["floor_label"],
        "levelL": r["water_level_l"],
        "capacityL": r["capacity_l"],
        "fillPercent": r["fill_pct"],
        "tempC": r["water_temp_c"],
        "tdsPpm": r["ro_tds_ppm"],
        "consumptionL": r["used_today_l"],
        "systemOk": r["system_ok"],
        "updatedAt": r["last_updated_at"],
        "coolerOn": r["cooler_on"],
        "roOn": r["ro_on"],
        "coolerMode": r["cooler_mode"],
        "roMode": r["ro_mode"],
        "targetTempC": r["target_temp_c"],
        "predictedL": r["predicted_today_l"],
        "flags": {
            "spillage": r["spillage"],
            "misuse": r["misuse"],
            "overcrowding": r["overcrowding"],
            "Chaos": r["chaos"],
        },
    }


def tank_json(r):
    return {
        "id": r["tank_code"],
        "name": r["tank_name"],
        "levelL": r["water_level_l"],
        "capacityL": r["capacity_l"],
        "fillPercent": r["fill_pct"],
        "lowLevelAlarmPct": r["low_level_alarm_pct"],
        "updatedAt": r["last_updated_at"],
    }


# ---------- Home and health ----------
@app.route('/')
def home():
    return '<h1>Welcome to Paani Pahra API</h1>'


@app.route('/api/health', methods=['GET'])
@limiter.limit(READ_LIMIT)
def health():
    try:
        query_one("SELECT 1 AS ok")
        return jsonify({"status": "ok", "database": "connected"}), 200
    except psycopg2.Error:
        return error("Database not reachable", 503)


# ---------- Public reads ----------
@app.route('/api/dashboard', methods=['GET'])
@limiter.limit(READ_LIMIT)
def dashboard():
    """The whole main dashboard in one call (fn_dashboard_json)."""
    row = query_one("SELECT fn_dashboard_json(%s) AS data", (site_id_param(),))
    return jsonify(row["data"])


@app.route('/api/coolers', methods=['GET'])
@limiter.limit(READ_LIMIT)
def get_coolers():
    rows = query_all("SELECT * FROM v_cooler_dashboard WHERE site_id = %s ORDER BY cooler_code",
                     (site_id_param(),))
    return jsonify({r["cooler_code"]: cooler_json(r) for r in rows})


@app.route('/api/coolers/<code>', methods=['GET'])
@limiter.limit(READ_LIMIT)
def get_cooler(code):
    cooler_or_404(code)
    return jsonify(cooler_json(query_one("SELECT * FROM v_cooler_dashboard WHERE cooler_code = %s", (code,))))


@app.route('/api/coolers/<code>/history', methods=['GET'])
@limiter.limit(READ_LIMIT)
def get_cooler_history(code):
    cooler_or_404(code)
    start, end = hours_param()
    rows = query_all("""
        SELECT r.reading_at, r.water_level_l, r.water_temp_c, r.ro_tds_ppm, r.water_meter_l
          FROM cooler_readings r JOIN coolers c ON c.cooler_id = r.cooler_id
         WHERE c.cooler_code = %s AND r.reading_at BETWEEN %s AND %s
         ORDER BY r.reading_at""", (code, start, end))
    return jsonify({"coolerId": code, "from": start.isoformat(), "to": end.isoformat(),
                    "readings": [{
                        "time": r["reading_at"], "waterLevel": r["water_level_l"],
                        "waterTemp": r["water_temp_c"], "roTds": r["ro_tds_ppm"],
                        "waterMeter": r["water_meter_l"]} for r in rows]})


@app.route('/api/main-tank', methods=['GET'])
@limiter.limit(READ_LIMIT)
def get_main_tanks():
    rows = query_all("SELECT * FROM v_tank_dashboard WHERE site_id = %s ORDER BY tank_code",
                     (site_id_param(),))
    return jsonify({"tanks": [tank_json(r) for r in rows],
                    "totalWaterLitres": sum(r["water_level_l"] for r in rows)})


@app.route('/api/main-tank/history', methods=['GET'])
@limiter.limit(READ_LIMIT)
def get_main_tank_history():
    start, end = hours_param()
    rows = query_all("""
        SELECT r.reading_at, t.tank_code, r.water_level_l, r.water_meter_l
          FROM tank_readings r JOIN tanks t ON t.tank_id = r.tank_id
         WHERE r.reading_at BETWEEN %s AND %s
         ORDER BY r.reading_at""", (start, end))
    return jsonify({"from": start.isoformat(), "to": end.isoformat(), "readings": rows})


@app.route('/api/alarms', methods=['GET'])
@limiter.limit(READ_LIMIT)
def get_open_alarms():
    rows = query_all("SELECT * FROM v_open_alarms WHERE site_id = %s ORDER BY raised_at DESC",
                     (site_id_param(),))
    return jsonify(rows)


@app.route('/api/forecast/site', methods=['GET'])
@limiter.limit(READ_LIMIT)
def get_site_forecast():
    rows = query_all("""
        SELECT forecast_date, predicted_l, actual_l FROM water_requirement_forecasts
         WHERE site_id = %s AND forecast_date >= fn_today()
         ORDER BY forecast_date LIMIT 14""", (site_id_param(),))
    return jsonify(rows)


@app.route('/api/usage/daily', methods=['GET'])
@limiter.limit(READ_LIMIT)
def get_daily_usage():
    try:
        days = max(1, min(int(request.args.get('days', 7)), 90))
    except ValueError:
        raise ApiError("days must be a whole number")
    rows = query_all("""
        SELECT usage_date, cooler_consumption_l, tank_consumption_l, avg_temp_c, max_temp_c,
               attendance_count, is_holiday
          FROM daily_campus_usage
         WHERE site_id = %s AND usage_date >= fn_today() - %s AND usage_date < fn_today()
         ORDER BY usage_date""", (site_id_param(), days))
    return jsonify(rows)


@app.route('/api/weather', methods=['GET'])
@limiter.limit(READ_LIMIT)
def get_weather_forecast():
    rows = query_all("""
        SELECT forecast_date, min_temp_c, max_temp_c, rain_probability_pct,
               rainfall_mm_expected, weather_description
          FROM weather_forecasts
         WHERE site_id = %s AND forecast_date >= fn_today()
         ORDER BY forecast_date LIMIT 7""", (site_id_param(),))
    return jsonify(rows)


# ---------- IoT devices (by CODE only, never by internal ID) ----------
@app.route('/api/device/heartbeat', methods=['POST'])
@require_role('device', 'admin')
def device_heartbeat():
    """Body: {"deviceCode": "CTRL-C-1A"}. Call every minute."""
    code = text(body(), "deviceCode")
    row = query_one("SELECT device_id FROM devices WHERE device_code = %s", (code,))
    if row is None:
        raise ApiError("Device not found", 404)
    now = datetime.now(timezone.utc)
    run("INSERT INTO device_heartbeat_readings (device_id, heartbeat_at) VALUES (%s, %s)",
        (row["device_id"], now))
    return jsonify({"status": "success", "receivedAt": now.isoformat()}), 200


@app.route('/api/device/cooler-reading', methods=['POST'])
@require_role('device', 'admin')
def device_cooler_reading():
    """Body: {"coolerCode": "C-1A", "waterLevel": 42.5, "waterTemp": 12.3,
              "roTds": 38, "waterMeter": 152340.5}. All five fields are required."""
    p = body()
    code = text(p, "coolerCode")
    level = number("waterLevel", p.get("waterLevel"), 0, 10000)
    temp = number("waterTemp", p.get("waterTemp"), -10, 80)
    tds = number("roTds", p.get("roTds"), 0, 10000)
    meter = number("waterMeter", p.get("waterMeter"), 0)

    row = query_one("""
        SELECT c.cooler_id, d.device_id FROM coolers c
          JOIN devices d ON d.cooler_id = c.cooler_id AND d.device_type = 'COOLER_CONTROLLER'
         WHERE c.cooler_code = %s""", (code,))
    if row is None:
        raise ApiError("Cooler not found", 404)

    now = datetime.now(timezone.utc)
    run("""INSERT INTO cooler_readings
             (cooler_id, device_id, reading_at, water_level_l, water_temp_c, ro_tds_ppm, water_meter_l)
           VALUES (%s, %s, %s, %s, %s, %s, %s)""",
        (row["cooler_id"], row["device_id"], now, level, temp, int(tds), meter))
    run("INSERT INTO device_heartbeat_readings (device_id, heartbeat_at) VALUES (%s, %s)",
        (row["device_id"], now))
    print(f"{g.client} cooler reading saved for {code}")
    return jsonify({"status": "success", "coolerCode": code, "receivedAt": now.isoformat()}), 200


@app.route('/api/device/tank-reading', methods=['POST'])
@require_role('device', 'admin')
def device_tank_reading():
    """Body: {"tankCode": "MT-01", "waterLevel": 3200, "waterMeter": 880500.0}"""
    p = body()
    code = text(p, "tankCode")
    level = number("waterLevel", p.get("waterLevel"), 0)
    meter = number("waterMeter", p.get("waterMeter"), 0)

    row = query_one("""
        SELECT t.tank_id, d.device_id FROM tanks t
          JOIN devices d ON d.tank_id = t.tank_id AND d.device_type = 'TANK_CONTROLLER'
         WHERE t.tank_code = %s""", (code,))
    if row is None:
        raise ApiError("Tank not found", 404)

    now = datetime.now(timezone.utc)
    run("""INSERT INTO tank_readings (tank_id, device_id, reading_at, water_level_l, water_meter_l)
           VALUES (%s, %s, %s, %s, %s)""",
        (row["tank_id"], row["device_id"], now, level, meter))
    run("INSERT INTO device_heartbeat_readings (device_id, heartbeat_at) VALUES (%s, %s)",
        (row["device_id"], now))
    print(f"{g.client} tank reading saved for {code}")
    return jsonify({"status": "success", "tankCode": code, "receivedAt": now.isoformat()}), 200


CAMERA_ALARMS = ('WATER_SPILLAGE', 'WATER_MISUSE', 'OVERCROWDING', 'CHAOS')


@app.route('/api/device/camera-alarm', methods=['POST'])
@require_role('device', 'admin')
def device_camera_alarm():
    """Body: {"coolerCode": "C-1B", "alarmType": "WATER_SPILLAGE", "active": true,
              "confidencePct": 91.2, "snapshotUrl": "https://..."}
       active=false clears the alarm."""
    p = body()
    code = text(p, "coolerCode")
    alarm_type = text(p, "alarmType").upper()
    if alarm_type not in CAMERA_ALARMS:
        raise ApiError("alarmType must be one of " + ", ".join(CAMERA_ALARMS))
    active = to_bool("active", p.get("active", True))

    row = query_one("""
        SELECT c.cooler_id, c.location_id, d.device_id FROM coolers c
          JOIN devices d ON d.location_id = c.location_id AND d.device_type = 'CCTV'
         WHERE c.cooler_code = %s""", (code,))
    if row is None:
        raise ApiError("Cooler or camera not found", 404)

    run("SELECT fn_set_alarm(%s, %s, %s, NULL, %s, %s, 'VISION_API')",
        (alarm_type, active, row["cooler_id"], row["device_id"], row["location_id"]))

    if active:
        confidence = number("confidencePct", p.get("confidencePct"), 0, 100, required=False)
        snapshot = text(p, "snapshotUrl", required=False)
        run("""UPDATE alarm_events
                  SET confidence_pct = COALESCE(%s, confidence_pct),
                      snapshot_url   = COALESCE(%s, snapshot_url)
                WHERE status = 'OPEN' AND alarm_type_code = %s AND cooler_id = %s""",
            (confidence, snapshot, alarm_type, row["cooler_id"]))
    return jsonify({"status": "success", "coolerCode": code,
                    "alarmType": alarm_type, "active": active}), 200


# ---------- Admin: controls and settings ----------
@app.route('/api/coolers/<code>/control', methods=['PUT', 'POST'])
@require_role('admin')
def set_cooler_control(code):
    """Body: {"output": "COOLER" | "RO", "mode": "AUTO" | "MANUAL", "on": true}
       "on" is required for MANUAL and ignored for AUTO."""
    p = body()
    output = text(p, "output").upper()
    mode = text(p, "mode").upper()
    on = to_bool("on", p["on"]) if p.get("on") is not None else None
    cooler = cooler_or_404(code)
    result = run("SELECT fn_set_cooler_control(%s, %s, %s, %s) AS result",
                 (cooler["cooler_id"], output, mode, on))
    print(f"{g.client} set {code} {output} to {mode} {on}")
    return jsonify({"status": "success", "coolerCode": code, "control": result["result"]}), 200


@app.route('/api/coolers/<code>/details', methods=['PUT', 'POST'])
@require_role('admin')
def update_cooler_details(code):
    """Body (any subset): {"tankCapacityL", "tankBottomAreaCm2", "tankDepthCm", "locationId"}"""
    p = body()
    cooler = cooler_or_404(code)
    cap = number("tankCapacityL", p.get("tankCapacityL"), 0, required=False)
    area = number("tankBottomAreaCm2", p.get("tankBottomAreaCm2"), 0, required=False)
    depth = number("tankDepthCm", p.get("tankDepthCm"), 0, required=False)
    run("""UPDATE coolers
              SET tank_capacity_l      = COALESCE(%s, tank_capacity_l),
                  tank_bottom_area_cm2 = COALESCE(%s, tank_bottom_area_cm2),
                  tank_depth_cm        = COALESCE(%s, tank_depth_cm)
            WHERE cooler_id = %s""", (cap, area, depth, cooler["cooler_id"]))
    return jsonify({"status": "success", "coolerCode": code}), 200


@app.route('/api/tanks/<code>', methods=['PUT', 'POST'])
@require_role('admin')
def update_tank(code):
    """Body (any subset): {"capacityL", "lowLevelAlarmPct"}"""
    p = body()
    tank = tank_or_404(code)
    cap = number("capacityL", p.get("capacityL"), 0, required=False)
    low = number("lowLevelAlarmPct", p.get("lowLevelAlarmPct"), 0, 100, required=False)
    run("""UPDATE tanks
              SET capacity_l          = COALESCE(%s, capacity_l),
                  low_level_alarm_pct = COALESCE(%s, low_level_alarm_pct)
            WHERE tank_id = %s""", (cap, low, tank["tank_id"]))
    return jsonify({"status": "success", "tankCode": code}), 200


@app.route('/api/alarms/<int:alarm_id>/resolve', methods=['PUT', 'POST'])
@require_role('admin')
def resolve_alarm(alarm_id):
    row = run("""UPDATE alarm_events SET status = 'RESOLVED', resolved_at = now()
                  WHERE alarm_event_id = %s AND status = 'OPEN'
              RETURNING alarm_event_id""", (alarm_id,))
    if row is None:
        raise ApiError("Open alarm not found", 404)
    return jsonify({"status": "success", "alarmEventId": alarm_id}), 200


# ---------- Prediction service and admin: forecasts ----------
@app.route('/api/forecast/site', methods=['POST'])
@require_role('predict', 'admin')
def save_site_forecast():
    """Body: {"date": "2026-12-06", "predictedL": 2650}"""
    p = body()
    day = to_date("date", p.get("date"))
    predicted = number("predictedL", p.get("predictedL"), 0)
    run("SELECT fn_save_requirement_forecast(%s, %s, %s)", (site_id_param(), day, predicted))
    return jsonify({"status": "success", "date": day.isoformat()}), 200


@app.route('/api/forecast/cooler', methods=['POST'])
@require_role('predict', 'admin')
def save_cooler_forecast():
    """Body: {"coolerCode": "C-1A", "date": "2026-12-06", "predictedL": 165, "targetTempC": 12.5}"""
    p = body()
    code = text(p, "coolerCode")
    day = to_date("date", p.get("date"))
    predicted = number("predictedL", p.get("predictedL"), 0)
    target = number("targetTempC", p.get("targetTempC"), 0, 40, required=False)
    cooler = cooler_or_404(code)
    run("SELECT fn_save_cooler_forecast(%s, %s, %s, %s)",
        (cooler["cooler_id"], day, predicted, target))
    return jsonify({"status": "success", "coolerCode": code, "date": day.isoformat()}), 200


@app.route('/api/admin/maintenance', methods=['POST'])
@require_role('admin')
def maintenance():
    """Body (optional): {"closeDay": "2026-12-04"}. Marks silent devices DOWN and,
    if a date is given, rolls that day's readings into the daily tables."""
    p = request.get_json(silent=True) or {}
    down = run("SELECT fn_check_devices_down() AS down")["down"]
    closed = None
    if p.get("closeDay"):
        closed = to_date("closeDay", p["closeDay"]).isoformat()
        run("SELECT fn_close_day(%s)", (date.fromisoformat(closed),))
    return jsonify({"status": "success", "devicesDown": down, "dayClosed": closed}), 200


# ---------- Errors and security headers ----------
@app.errorhandler(404)
def not_found(e):
    return error("Not found", 404)


@app.errorhandler(405)
def method_not_allowed(e):
    return error("Method not allowed", 405)


@app.errorhandler(413)
def too_large(e):
    return error("Request too large", 413)


@app.errorhandler(429)
def rate_limited(e):
    return error("Too many requests, slow down", 429)


@app.after_request
def security_headers(resp):
    resp.headers['X-Content-Type-Options'] = 'nosniff'
    resp.headers['X-Frame-Options'] = 'DENY'
    resp.headers['Referrer-Policy'] = 'no-referrer'
    if request.path.startswith('/api/'):
        resp.headers['Cache-Control'] = 'no-store'
    return resp


if __name__ == '__main__':
    app.run(debug=False)   # local testing only; Render runs gunicorn