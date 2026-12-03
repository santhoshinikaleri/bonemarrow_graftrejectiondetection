"""SQLite persistence for the patient registry and longitudinal risk assessments."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager

from config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS patients (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mrn TEXT UNIQUE NOT NULL,
    name TEXT,
    age REAL,
    gender TEXT,
    diagnosis TEXT,
    transplant_date TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS assessments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    day_post_tx INTEGER,
    model_key TEXT,
    model_name TEXT,
    probability REAL,
    label TEXT,
    band TEXT,
    note TEXT,
    record_json TEXT,
    result_json TEXT,
    clinician_comment TEXT
);
CREATE INDEX IF NOT EXISTS idx_assess_patient ON assessments(patient_id, created_at);
"""

RANKED = """WITH ranked AS (
    SELECT a.*, ROW_NUMBER() OVER (PARTITION BY patient_id ORDER BY created_at DESC, id DESC) AS rn FROM assessments a)"""


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


@contextmanager
def session():
    con = _connect()
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db():
    with session() as c:
        c.executescript(SCHEMA)


def _rows(cur):
    return [dict(r) for r in cur.fetchall()]


def list_patients(query: str | None = None) -> list[dict]:
    like = f"%{query.strip()}%" if query and query.strip() else None
    with session() as c:
        return _rows(c.execute(RANKED + """
            SELECT p.*,
                   (SELECT COUNT(*) FROM assessments x WHERE x.patient_id = p.id) AS n_assessments,
                   l.probability AS latest_probability, l.band AS latest_band, l.label AS latest_label,
                   l.created_at AS latest_at, l.day_post_tx AS latest_day, pr.probability AS previous_probability
            FROM patients p
            LEFT JOIN ranked l ON l.patient_id = p.id AND l.rn = 1
            LEFT JOIN ranked pr ON pr.patient_id = p.id AND pr.rn = 2
            WHERE (? IS NULL OR p.mrn LIKE ? OR p.name LIKE ? OR p.diagnosis LIKE ?)
            ORDER BY COALESCE(l.created_at, p.created_at) DESC, p.id DESC""", (like, like, like, like)))


def create_patient(data: dict) -> dict:
    mrn = (data.get("mrn") or "").strip()
    if not mrn:
        raise ValueError("Patient ID / MRN is required.")
    age = data.get("age")
    try:
        age = float(age) if age not in (None, "") else None
    except (TypeError, ValueError):
        raise ValueError("Age must be a number.")
    with session() as c:
        try:
            cur = c.execute("INSERT INTO patients (mrn, name, age, gender, diagnosis, transplant_date) VALUES (?,?,?,?,?,?)",
                            (mrn[:64], (data.get("name") or "").strip()[:120], age, (data.get("gender") or "")[:16],
                             (data.get("diagnosis") or "")[:64], (data.get("transplant_date") or "")[:10]))
        except sqlite3.IntegrityError:
            raise ValueError(f"A patient with ID '{mrn}' already exists.")
        pid = cur.lastrowid
    return get_patient(pid)


def get_patient(pid: int) -> dict | None:
    with session() as c:
        row = c.execute("SELECT * FROM patients WHERE id = ?", (pid,)).fetchone()
        if row is None:
            return None
        p = dict(row)
        p["assessments"] = _rows(c.execute(
            "SELECT id, created_at, day_post_tx, model_key, model_name, probability, label, band, clinician_comment, "
            "substr(note, 1, 160) AS note_preview FROM assessments WHERE patient_id = ? ORDER BY created_at ASC, id ASC", (pid,)))
    return p


def delete_patient(pid: int) -> bool:
    with session() as c:
        return c.execute("DELETE FROM patients WHERE id = ?", (pid,)).rowcount > 0


def add_assessment(pid: int, payload: dict) -> dict:
    result = payload.get("result") or {}
    if "probability" not in result:
        raise ValueError("Assessment result is missing.")
    day = payload.get("day_post_tx")
    try:
        day = int(day) if day not in (None, "") else None
    except (TypeError, ValueError):
        raise ValueError("Day post-transplant must be an integer.")
    with session() as c:
        if c.execute("SELECT 1 FROM patients WHERE id = ?", (pid,)).fetchone() is None:
            raise LookupError("Patient not found.")
        model = result.get("model") or {}
        cur = c.execute(
            "INSERT INTO assessments (patient_id, day_post_tx, model_key, model_name, probability, label, band, note, "
            "record_json, result_json, clinician_comment) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (pid, day, model.get("key"), model.get("name"), float(result["probability"]), result.get("label"), result.get("band"),
             payload.get("note") or "", json.dumps(result.get("record") or {}), json.dumps(result),
             (payload.get("comment") or "")[:2000]))
        aid = cur.lastrowid
    return get_assessment(aid)


def get_assessment(aid: int) -> dict | None:
    with session() as c:
        row = c.execute("SELECT a.*, p.mrn, p.name AS patient_name, p.age AS patient_age, p.gender AS patient_gender, "
                        "p.diagnosis AS patient_diagnosis FROM assessments a JOIN patients p ON p.id = a.patient_id "
                        "WHERE a.id = ?", (aid,)).fetchone()
    if row is None:
        return None
    a = dict(row)
    a["result"] = json.loads(a.pop("result_json") or "{}")
    a["record"] = json.loads(a.pop("record_json") or "{}")
    return a


def delete_assessment(aid: int) -> bool:
    with session() as c:
        return c.execute("DELETE FROM assessments WHERE id = ?", (aid,)).rowcount > 0


def stats() -> dict:
    patients = list_patients()
    with session() as c:
        n_assess = c.execute("SELECT COUNT(*) FROM assessments").fetchone()[0]
        recent = _rows(c.execute(
            "SELECT a.id, a.created_at, a.day_post_tx, a.model_name, a.probability, a.label, a.band, p.id AS patient_id, "
            "p.mrn, p.name FROM assessments a JOIN patients p ON p.id = a.patient_id ORDER BY a.created_at DESC, a.id DESC LIMIT 8"))
        by_band = {r["band"]: r["n"] for r in _rows(c.execute("SELECT band, COUNT(*) AS n FROM assessments GROUP BY band"))}
    alerts, latest_bands = [], {"high": 0, "borderline": 0, "low": 0, "none": 0}
    for p in patients:
        latest_bands[p["latest_band"] or "none"] = latest_bands.get(p["latest_band"] or "none", 0) + 1
        if p["latest_probability"] is None:
            continue
        reasons = []
        if p["latest_label"] == "High-Risk":
            reasons.append(f"latest risk {p['latest_probability'] * 100:.0f}%")
        if p["previous_probability"] is not None and p["latest_probability"] - p["previous_probability"] >= 0.15:
            reasons.append(f"risk rose {(p['latest_probability'] - p['previous_probability']) * 100:.0f} pts")
        if reasons:
            alerts.append(dict(patient_id=p["id"], mrn=p["mrn"], name=p["name"], probability=p["latest_probability"],
                               reasons=reasons, at=p["latest_at"]))
    return dict(n_patients=len(patients), n_assessments=n_assess, high_risk_patients=latest_bands.get("high", 0),
                n_alerts=len(alerts), alerts=sorted(alerts, key=lambda a: -a["probability"])[:10], recent=recent,
                latest_bands=latest_bands, assessments_by_band=by_band)
