"""GraftGuard AI - Flask application.

    python app.py            -> http://127.0.0.1:5000
"""
from __future__ import annotations

import io
import logging
import threading
import uuid
from collections import OrderedDict

import pandas as pd
from flask import Flask, Response, abort, jsonify, render_template, request

import db
from config import BORDERLINE_BAND, HIGH_RISK_THRESHOLD, MAX_UPLOAD_MB, SECRET_KEY
from ml.data import load_raw
from ml.llm import LLMError
from ml.predictor import ArtifactsMissing, GraftGuardPredictor
from ml.schema import FEATURES, PROTOCOLS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("graftguard")

app = Flask(__name__)
app.config.update(SECRET_KEY=SECRET_KEY, MAX_CONTENT_LENGTH=MAX_UPLOAD_MB * 1024 * 1024, JSON_SORT_KEYS=False)

MAX_NOTE_CHARS = 20_000
_predictor: GraftGuardPredictor | None = None
_predictor_error: str | None = None
_predictor_lock = threading.Lock()
_batch_results: OrderedDict[str, str] = OrderedDict()


def get_predictor() -> GraftGuardPredictor:
    global _predictor, _predictor_error
    if _predictor is None:
        with _predictor_lock:
            if _predictor is None:
                try:
                    _predictor = GraftGuardPredictor()
                    _predictor_error = None
                except ArtifactsMissing as exc:
                    _predictor_error = str(exc)
                    raise
    return _predictor


def _warmup():
    try:
        get_predictor().encoder.load()
        log.info("Predictor and clinical language model ready.")
    except ArtifactsMissing as exc:
        log.warning(str(exc))
    except Exception:
        log.exception("Warm-up failed")


class ApiError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


@app.errorhandler(ApiError)
def _api_error(exc):
    return jsonify(error=str(exc)), exc.status


@app.errorhandler(ArtifactsMissing)
def _artifacts_missing(exc):
    return jsonify(error=str(exc)), 503


@app.errorhandler(413)
def _too_large(_):
    return jsonify(error=f"Upload too large (max {MAX_UPLOAD_MB} MB)."), 413


def body() -> dict:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ApiError("Expected a JSON object body.")
    return data


def note_from(data) -> str | None:
    note = data.get("note")
    if note is not None and not isinstance(note, str):
        raise ApiError("'note' must be a string.")
    if note and len(note) > MAX_NOTE_CHARS:
        raise ApiError(f"Clinical note is too long (max {MAX_NOTE_CHARS} characters).")
    return note


def record_from(data) -> dict:
    rec = data.get("record") or {}
    if not isinstance(rec, dict):
        raise ApiError("'record' must be an object.")
    return rec


@app.context_processor
def inject_globals():
    return dict(model_ready=_predictor is not None, model_error=_predictor_error)


# --------------------------------------------------------------------------- pages
@app.route("/")
def dashboard():
    return render_template("dashboard.html", page="dashboard")


@app.route("/assess")
def assess():
    return render_template("assess.html", page="assess")


@app.route("/whatif")
def whatif():
    return render_template("whatif.html", page="whatif")


@app.route("/batch")
def batch():
    return render_template("batch.html", page="batch")


@app.route("/patients")
def patients():
    return render_template("patients.html", page="patients")


@app.route("/patients/<int:pid>")
def patient_detail(pid):
    p = db.get_patient(pid)
    if p is None:
        abort(404)
    return render_template("patient.html", page="patients", patient=p)


@app.route("/models")
def models_page():
    return render_template("models.html", page="models")


@app.route("/about")
def about():
    return render_template("about.html", page="about")


@app.route("/report/<int:aid>")
def report(aid):
    a = db.get_assessment(aid)
    if a is None:
        abort(404)
    return render_template("report.html", page="report", assessment=a)


# --------------------------------------------------------------------------- API: inference
@app.get("/api/meta")
def api_meta():
    try:
        status = get_predictor().status()
    except ArtifactsMissing as exc:
        status = dict(error=str(exc), models=[], default_model=None, threshold=HIGH_RISK_THRESHOLD,
                      borderline=list(BORDERLINE_BAND), llm=dict(enabled=False), language_model=dict(loaded=False))
    return jsonify(features=FEATURES, protocols=PROTOCOLS, **status)


@app.post("/api/predict")
def api_predict():
    data = body()
    try:
        result = get_predictor().predict(
            record=record_from(data), note=note_from(data), model_key=data.get("model") or None,
            explain=bool(data.get("explain", True)), text_explain=bool(data.get("text_explain", True)),
            use_llm=bool(data.get("use_llm", False)), consensus=bool(data.get("consensus", True)),
            use_note_fields=bool(data.get("use_note_fields", True)))
    except ValueError as exc:
        raise ApiError(str(exc))
    return jsonify(result)


@app.post("/api/extract")
def api_extract():
    data = body()
    note = note_from(data) or ""
    pred = get_predictor()
    out = pred.nlp.extract(note)
    out["source"] = "rules"
    if data.get("use_llm"):
        if not (pred.llm and pred.llm.enabled):
            raise ApiError("LLM-assisted extraction is not configured.")
        try:
            llm_out = pred.llm.extract(note)
        except LLMError as exc:
            raise ApiError(str(exc), 502)
        from ml.data import normalise_record
        llm_fields = {k: v for k, v in normalise_record(llm_out["fields"]).items() if v is not None}
        out.update(fields={**out["fields"], **llm_fields}, llm_evidence=llm_out["evidence"], source="llm")
    return jsonify(out)


@app.get("/api/sample")
def api_sample():
    risk = request.args.get("risk", "random")
    if risk not in ("random", "high", "low"):
        raise ApiError("risk must be random, high or low.")
    return jsonify(get_predictor().sample(risk))


@app.post("/api/sensitivity")
def api_sensitivity():
    data = body()
    try:
        return jsonify(get_predictor().sensitivity(record_from(data), note_from(data), data.get("model") or None,
                                                   data.get("feature") or ""))
    except ValueError as exc:
        raise ApiError(str(exc))


@app.post("/api/narrative")
def api_narrative():
    data = body()
    result = data.get("result")
    if not isinstance(result, dict) or "probability" not in result:
        raise ApiError("A prediction result is required.")
    pred = get_predictor()
    use_llm = bool(data.get("use_llm"))
    try:
        return jsonify(pred.narrative(result, use_llm=use_llm, note=note_from(data)))
    except LLMError as exc:
        fallback = pred.narrative(result, use_llm=False)
        fallback["warning"] = str(exc)
        return jsonify(fallback)
    except (KeyError, TypeError) as exc:
        raise ApiError(f"Malformed result payload: {exc}")


@app.post("/api/ask")
def api_ask():
    data = body()
    question = (data.get("question") or "").strip()
    if not question:
        raise ApiError("Please enter a question.")
    pred = get_predictor()
    if not (pred.llm and pred.llm.enabled):
        raise ApiError("Case Q&A requires the clinical LLM assistant, which is not configured.")
    result = data.get("result") or {}
    context = dict(probability=result.get("probability"), label=result.get("label"), model=(result.get("model") or {}).get("name"),
                   uncertainty=result.get("uncertainty"), record=result.get("record"), indicators=result.get("indicators"),
                   top_shap=(result.get("shap") or {}).get("contributions", [])[:12], clinical_note=note_from(data))
    try:
        return jsonify(answer=pred.llm.ask(question[:1000], context))
    except LLMError as exc:
        raise ApiError(str(exc), 502)


# --------------------------------------------------------------------------- API: batch
TEMPLATE_COLUMNS = ["patient_id", "note"] + [f["name"] for f in FEATURES if not f.get("leaky") and not f.get("derived")]


@app.get("/api/batch/template.csv")
def api_batch_template():
    pred = get_predictor()
    rows = []
    for i, risk in enumerate(("high", "low", "random")):
        s = pred.sample(risk)
        row = dict(patient_id=s["patient_id"], **{k: s["record"].get(k) for k in TEMPLATE_COLUMNS[2:]})
        row["note"] = s["note"] if i != 1 else ""
        if i == 2:  # note-only example
            row = dict(patient_id=s["patient_id"], note=s["note"])
        rows.append(row)
    csv = pd.DataFrame(rows, columns=TEMPLATE_COLUMNS).to_csv(index=False)
    return Response(csv, mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=graftguard_batch_template.csv"})


@app.post("/api/batch")
def api_batch():
    f = request.files.get("file")
    if f is None or not f.filename:
        raise ApiError("Please choose a CSV file.")
    if not f.filename.lower().endswith(".csv"):
        raise ApiError("Only .csv files are supported.")
    try:
        df = pd.read_csv(io.BytesIO(f.read()), dtype=str, na_values=["", "?", "NA", "nan"], keep_default_na=False)
    except Exception as exc:
        raise ApiError(f"Could not read CSV: {exc}")
    if df.empty:
        raise ApiError("The CSV file has no rows.")
    df.columns = [c.strip() for c in df.columns]
    rows = get_predictor().predict_batch(df, request.form.get("model") or None)
    token = uuid.uuid4().hex
    out = pd.DataFrame([{**r, "high_indicators": "; ".join(r["high_indicators"])} for r in rows])
    _batch_results[token] = out.to_csv(index=False)
    while len(_batch_results) > 20:
        _batch_results.popitem(last=False)
    ok = [r for r in rows if r["error"] is None]
    summary = dict(n=len(rows), errors=len(rows) - len(ok), truncated=len(df) > len(rows),
                   high=sum(r["band"] == "high" for r in ok), borderline=sum(r["band"] == "borderline" for r in ok),
                   low=sum(r["band"] == "low" for r in ok),
                   high_risk=sum(r["label"] == "High-Risk" for r in ok))
    return jsonify(token=token, rows=rows, summary=summary)


@app.get("/api/batch/<token>.csv")
def api_batch_download(token):
    csv = _batch_results.get(token)
    if csv is None:
        abort(404)
    return Response(csv, mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=graftguard_batch_results.csv"})


# --------------------------------------------------------------------------- API: registry
@app.get("/api/patients")
def api_patients():
    return jsonify(db.list_patients(request.args.get("q")))


@app.post("/api/patients")
def api_create_patient():
    try:
        return jsonify(db.create_patient(body())), 201
    except ValueError as exc:
        raise ApiError(str(exc))


@app.get("/api/patients/<int:pid>")
def api_patient(pid):
    p = db.get_patient(pid)
    if p is None:
        raise ApiError("Patient not found.", 404)
    return jsonify(p)


@app.delete("/api/patients/<int:pid>")
def api_delete_patient(pid):
    if not db.delete_patient(pid):
        raise ApiError("Patient not found.", 404)
    return jsonify(ok=True)


@app.post("/api/patients/<int:pid>/assessments")
def api_add_assessment(pid):
    try:
        return jsonify(db.add_assessment(pid, body())), 201
    except LookupError as exc:
        raise ApiError(str(exc), 404)
    except ValueError as exc:
        raise ApiError(str(exc))


@app.get("/api/assessments/<int:aid>")
def api_assessment(aid):
    a = db.get_assessment(aid)
    if a is None:
        raise ApiError("Assessment not found.", 404)
    return jsonify(a)


@app.delete("/api/assessments/<int:aid>")
def api_delete_assessment(aid):
    if not db.delete_assessment(aid):
        raise ApiError("Assessment not found.", 404)
    return jsonify(ok=True)


@app.get("/api/stats")
def api_stats():
    s = db.stats()
    try:
        pred = get_predictor()
        default = pred.catalog[pred.default_model]
        s["model"] = dict(default)
        s["system"] = dict(language_model_loaded=pred.encoder._model is not None, language_model=pred.encoder.name,
                           language_model_error=pred.encoder.error, llm=pred.llm.status() if pred.llm else None,
                           trained_at=pred.deploy.get("trained_at"), n_models=len(pred.catalog))
    except ArtifactsMissing as exc:
        s["model"] = None
        s["system"] = dict(error=str(exc))
    return jsonify(s)


@app.get("/api/metrics")
def api_metrics():
    return jsonify(get_predictor().metrics)


@app.get("/api/dataset")
def api_dataset():
    df = load_raw()
    return jsonify(n=len(df), adverse=int(df["survival_status"].sum()),
                   disease=df["disease"].value_counts().to_dict(), stem_cell_source=df["stem_cell_source"].value_counts().to_dict())


@app.get("/health")
def health():
    return jsonify(status="ok", model_ready=_predictor is not None)


db.init_db()

if __name__ == "__main__":
    threading.Thread(target=_warmup, daemon=True).start()
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
