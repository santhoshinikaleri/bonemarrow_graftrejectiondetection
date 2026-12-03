"""Real-time inference service: loads deployed artifacts, fuses form + note inputs, predicts risk,
quantifies uncertainty and produces explanations."""
from __future__ import annotations

import json
import math
import threading
import time

import joblib
import numpy as np
import pandas as pd
import torch

from config import ARTIFACT_DIR, BORDERLINE_BAND, HIGH_RISK_THRESHOLD, NOTES_CSV
from .data import load_raw, normalise_record, records_to_frame
from .explain import attention_scores, integrated_gradients_text, shapley_values, text_evidence
from .llm import ClinicalLLM, LLMError, local_summary
from .models_dl import TorchModel
from .nlp import ClinicalNLP, split_sentences
from .rules import clinical_indicators
from .schema import FEATURE_MAP, ID_COL, SENTINEL_CUTOFF, TARGET, feature_label
from .text_encoder import ClinicalBERTEncoder

ENSEMBLE_MEMBERS = ["graft_fusion", "xgboost", "random_forest"]
TEXT_MODELS = {"clinical_text", "graft_fusion", "ensemble"}
MAX_BATCH_ROWS = 500


class ArtifactsMissing(RuntimeError):
    pass


def display_value(name: str, v) -> str:
    if v is None:
        return "not documented"
    spec = FEATURE_MAP.get(name, {})
    if spec.get("type") == "day":
        return "never" if v >= SENTINEL_CUTOFF else f"day +{v:.0f}"
    if name == "CMV_status":
        return {0: "D-/R-", 1: "D+/R-", 2: "D-/R+", 3: "D+/R+"}.get(int(v), str(v))
    if spec.get("type") == "num":
        return f"{v:.4g} {spec.get('unit', '')}".strip()
    return str(v).replace("_", " ")


def risk_band(p: float) -> str:
    if p >= BORDERLINE_BAND[1]:
        return "high"
    if p <= BORDERLINE_BAND[0]:
        return "low"
    return "borderline"


def _clean(v):
    return None if isinstance(v, float) and math.isnan(v) else v


GRAFT_FAILURE_KEYS = {"anc_fail", "anc_delay", "plt_fail", "note_rejection"}


def clinical_alert(label: str, indicators: list[dict]) -> dict | None:
    """Flag guideline signals alongside (never instead of) the model output."""
    high = [i for i in indicators if i["severity"] == "high"]
    failure = [i["title"] for i in high if i["key"] in GRAFT_FAILURE_KEYS]
    if failure:
        return dict(level="critical", discordant=label == "Low-Risk",
                    message=("Graft-failure signals present: " + "; ".join(failure) +
                             (". The model score is low, but these findings warrant urgent clinical review "
                              "(chimerism, marrow assessment)." if label == "Low-Risk" else
                              ". Consistent with the high model risk - urgent clinical review recommended.")))
    if high and label == "Low-Risk":
        return dict(level="warning", discordant=True,
                    message=f"Model predicts low risk but {len(high)} high-severity indicator(s) are present "
                            f"({'; '.join(i['title'] for i in high[:3])}). Review before relying on the score.")
    return None


class GraftGuardPredictor:
    def __init__(self, artifact_dir=ARTIFACT_DIR, load_llm: bool = True):
        if not (artifact_dir / "deploy.json").exists():
            raise ArtifactsMissing("Model artifacts not found - run `python -m ml.train` first.")
        self.deploy = json.loads((artifact_dir / "deploy.json").read_text())
        mpath = artifact_dir / "metrics.json"
        self.metrics = json.loads(mpath.read_text()) if mpath.exists() else {}
        self.pre = joblib.load(artifact_dir / "preprocessor.joblib")
        self.ml = joblib.load(artifact_dir / "ml_models.joblib")
        states = torch.load(artifact_dir / "dl_models.pt", map_location="cpu", weights_only=False)
        self.dl = {k: TorchModel.from_state(s) for k, s in states.items()}
        self.background = pd.read_csv(artifact_dir / "background.csv", dtype=object)
        self.catalog = {m["key"]: m for m in self.deploy["models"]}
        self.default_model = self.deploy["default_model"]
        self.encoder = ClinicalBERTEncoder()
        self.nlp = ClinicalNLP()
        self.llm = ClinicalLLM() if load_llm else None
        self._lock = threading.RLock()
        self._samples = None

    # ------------------------------------------------------------------ info
    def status(self) -> dict:
        return dict(default_model=self.default_model, models=list(self.catalog.values()), threshold=HIGH_RISK_THRESHOLD,
                    borderline=list(BORDERLINE_BAND), trained_at=self.deploy.get("trained_at"),
                    language_model=dict(name=self.encoder.name, loaded=self.encoder._model is not None, error=self.encoder.error),
                    llm=self.llm.status() if self.llm else dict(enabled=False))

    def samples(self) -> pd.DataFrame:
        if self._samples is None:
            raw = load_raw()
            notes = pd.read_csv(NOTES_CSV)[[ID_COL, "note"]]
            self._samples = raw.merge(notes, on=ID_COL)
        return self._samples

    def sample(self, risk: str = "random", rng=None) -> dict:
        rng = rng or np.random.default_rng()
        df = self.samples()
        if risk in ("high", "low"):
            df = df[df[TARGET] == (1 if risk == "high" else 0)]
        row = df.iloc[int(rng.integers(len(df)))]
        record = {k: _clean(row[k]) for k in FEATURE_MAP if k in row.index and not FEATURE_MAP[k].get("leaky")}
        return dict(patient_id=f"UCI-{int(row[ID_COL]):03d}", record=normalise_record(record), note=row["note"],
                    observed_outcome="adverse (deceased)" if int(row[TARGET]) == 1 else "alive at follow-up")

    # ------------------------------------------------------------------ core probability
    def _dl_proba(self, model: TorchModel, X: np.ndarray, text, batch: int = 256) -> np.ndarray:
        net = model.net
        emb, mask = text if text is not None else (np.zeros((1, 1, 768), np.float32), np.zeros((1, 1), bool))
        out = []
        with torch.no_grad():
            if model.uses_text:
                t, m = net.encode_text(torch.as_tensor(emb), torch.as_tensor(mask))
            else:
                t = m = None
            for s in range(0, len(X), batch):
                xb = torch.as_tensor(X[s:s + batch])
                out.append(torch.sigmoid(net.predict_from(xb, t, m)[0]).numpy())
        return np.concatenate(out)

    def proba_frame(self, key: str, frame: pd.DataFrame, text=None) -> np.ndarray:
        if key == "ensemble":
            return np.mean([self.proba_frame(k, frame, text) for k in ENSEMBLE_MEMBERS], axis=0)
        X = self.pre.transform(frame)
        if key in self.ml:
            return self.ml[key].predict_proba(X)[:, 1]
        return self._dl_proba(self.dl[key], X, text)

    # ------------------------------------------------------------------ input fusion
    def prepare(self, record: dict | None, note: str | None, use_note_fields: bool = True, use_llm: bool = False):
        note = (note or "").strip() or None
        warnings, sources = [], {}
        merged = {k: None for k in FEATURE_MAP}
        extraction = llm_evidence = None
        if note:
            extraction = self.nlp.extract(note)
            if use_note_fields:
                for k, v in extraction["fields"].items():
                    merged[k], sources[k] = v, "note"
                if use_llm and self.llm is not None:
                    try:
                        llm_out = self.llm.extract(note)
                        for k, v in normalise_record(llm_out["fields"]).items():
                            if v is not None and k in llm_out["fields"]:
                                merged[k], sources[k] = v, "llm"
                        llm_evidence = llm_out["evidence"]
                    except LLMError as exc:
                        warnings.append(str(exc))
        for k, v in normalise_record(record or {}).items():
            if v is not None and (record or {}).get(k) not in (None, ""):
                merged[k], sources[k] = v, "form"
        for k, spec in FEATURE_MAP.items():
            if spec.get("derived") and sources.get(k) != "form":
                merged[k] = None
        merged = normalise_record(merged)
        for k in FEATURE_MAP:
            if merged[k] is None:
                sources[k] = "imputed"
            else:
                sources.setdefault(k, "derived")
        return note, merged, sources, extraction, llm_evidence, warnings

    def _text(self, note, warnings):
        if not note:
            return None, None
        if not self.encoder.load():
            warnings.append(f"Clinical language model unavailable ({self.encoder.error}); text models disabled.")
            return None, None
        emb, mask, offsets, truncated = self.encoder.encode_one(note)
        if truncated:
            warnings.append("Note exceeds 384 tokens - the language model saw the first 384 tokens only.")
        return (emb, mask), offsets

    # ------------------------------------------------------------------ prediction
    def predict(self, record=None, note=None, model_key=None, explain=True, text_explain=True, n_perm=16,
                use_note_fields=True, use_llm=False, consensus=True) -> dict:
        t_start = time.perf_counter()
        key = model_key or self.default_model
        if key not in self.catalog:
            raise ValueError(f"Unknown model '{key}'.")
        with self._lock:
            note, merged, sources, extraction, llm_evidence, warnings = self.prepare(record, note, use_note_fields, use_llm)
            n_known = sum(1 for k in self.pre.input_columns if merged.get(k) is not None)
            if n_known == 0:
                raise ValueError("No clinical information provided - fill in the form or paste a clinical note.")
            text, offsets = self._text(note, warnings)
            if key == "clinical_text" and text is None:
                raise ValueError("ClinicalBERT-AttnNet analyses the clinical note only - please provide a note.")
            if key in TEXT_MODELS and text is None and key != "clinical_text":
                warnings.append("No clinical note: multimodal model is running on structured data only.")
            t_prep = time.perf_counter()

            frame = records_to_frame([merged])[self.pre.input_columns]
            prob = float(self.proba_frame(key, frame, text)[0])
            uncertainty = {}
            if key in self.dl:
                X = self.pre.transform(frame)
                emb, mask = text if text is not None else (np.zeros((1, 1, 768), np.float32), np.zeros((1, 1), bool))
                _, std = self.dl[key].predict_proba(X, emb, mask, mc_samples=20)
                uncertainty["mc_dropout_std"] = float(std[0])
            cons = []
            if consensus:
                for k, meta in self.catalog.items():
                    if k == "clinical_text" and text is None:
                        continue
                    pk = prob if k == key else float(self.proba_frame(k, frame, text)[0])
                    cons.append(dict(key=k, name=meta["name"], family=meta["family"], probability=pk))
                ps = np.array([c["probability"] for c in cons])
                uncertainty.update(consensus_mean=float(ps.mean()), consensus_std=float(ps.std()), n_models=len(cons),
                                   agreement=float(np.mean((ps >= HIGH_RISK_THRESHOLD) == (prob >= HIGH_RISK_THRESHOLD))))
            t_pred = time.perf_counter()

            result = dict(
                probability=prob, label="High-Risk" if prob >= HIGH_RISK_THRESHOLD else "Low-Risk", band=risk_band(prob),
                threshold=HIGH_RISK_THRESHOLD, model=dict(key=key, **{k: self.catalog[key][k] for k in ("name", "family", "modality")}),
                uncertainty=uncertainty, consensus=sorted(cons, key=lambda c: -c["probability"]),
                record={k: merged[k] for k in FEATURE_MAP if not FEATURE_MAP[k].get("leaky")},
                field_sources={k: v for k, v in sources.items() if not FEATURE_MAP[k].get("leaky")},
                completeness=n_known / len(self.pre.input_columns),
                entities=(extraction or {}).get("entities", []), llm_evidence=llm_evidence, warnings=warnings,
            )
            ind = clinical_indicators(merged)
            for e in result["entities"]:
                if e["category"] == "rejection" and not e["negated"]:
                    ind.insert(0, dict(key="note_rejection", title=f"Note mentions: {e['label']}",
                                       detail=f"\"{e['text']}\" documented in the clinical note.", severity="high",
                                       category="rejection"))
                    break
            result["indicators"] = ind
            result["alert"] = clinical_alert(result["label"], ind)

            if explain and key != "clinical_text":
                cols = self.pre.input_columns
                phi, base, fx = shapley_values(lambda f: self.proba_frame(key, f, text), merged, self.background, cols,
                                               n_perm=n_perm, seed=0)
                result["shap"] = dict(base=base, fx=fx, method="Monte-Carlo permutation Shapley values", contributions=sorted(
                    [dict(feature=f, label=feature_label(f), value=merged.get(f), display=display_value(f, merged.get(f)),
                          phi=float(v), source=sources.get(f)) for f, v in zip(cols, phi)], key=lambda c: -abs(c["phi"])))
            t_shap = time.perf_counter()

            if explain and text_explain and text is not None and key in TEXT_MODELS:
                net_key = "clinical_text" if key == "clinical_text" else "graft_fusion"
                X = self.pre.transform(frame)
                emb, mask = text
                scores = integrated_gradients_text(self.dl[net_key].net, X, emb, mask)
                ev = text_evidence(note, offsets, scores, split_sentences(note))
                att = attention_scores(self.dl[net_key].net, X, emb, mask)
                amax = float(att.max()) or 1.0
                ev["attention"] = [dict(start=s, end=e, score=round(float(a) / amax, 4))
                                   for (s, e), a in zip(offsets, att) if e > s]
                ev["method"] = f"Integrated Gradients over Bio_ClinicalBERT embeddings ({self.catalog[net_key]['name']})"
                result["text_evidence"] = ev
            t_end = time.perf_counter()
            result["timing_ms"] = dict(prepare=round((t_prep - t_start) * 1000), predict=round((t_pred - t_prep) * 1000),
                                       shap=round((t_shap - t_pred) * 1000), text=round((t_end - t_shap) * 1000),
                                       total=round((t_end - t_start) * 1000))
            return result

    def sensitivity(self, record, note, model_key, feature, n: int = 15) -> dict:
        key = model_key or self.default_model
        spec = FEATURE_MAP.get(feature)
        if spec is None or spec.get("leaky"):
            raise ValueError(f"Unknown feature '{feature}'.")
        with self._lock:
            note, merged, _, _, _, warnings = self.prepare(record, note)
            text, _ = self._text(note, warnings)
            if spec["type"] == "cat":
                values = list(spec["options"])
            else:
                values = [float(v) for v in np.unique(np.round(np.linspace(spec["min"], spec["max"], n), 2))]
                if spec["type"] == "day":
                    values.append(1_000_000.0)
            rows = []
            for v in values:
                r = dict(merged)
                r[feature] = v
                for k, s in FEATURE_MAP.items():
                    if s.get("derived") and k != feature:
                        r[k] = None
                rows.append(normalise_record(r))
            frame = records_to_frame(rows)[self.pre.input_columns]
            probs = self.proba_frame(key, frame, text)
        return dict(feature=feature, label=spec["label"], type=spec["type"], values=values,
                    display=[display_value(feature, v) for v in values], probabilities=[float(p) for p in probs],
                    current=merged.get(feature), current_display=display_value(feature, merged.get(feature)))

    def predict_batch(self, df: pd.DataFrame, model_key=None, note_col: str = "note") -> list[dict]:
        rows = []
        for i, (_, row) in enumerate(df.head(MAX_BATCH_ROWS).iterrows()):
            record = {k: _clean(row[k]) for k in FEATURE_MAP if k in row.index}
            note = row[note_col] if note_col in row.index and isinstance(row[note_col], str) else None
            pid = row.get("patient_id", row.get(ID_COL, i + 1))
            try:
                r = self.predict(record, note, model_key, explain=False, consensus=False)
                rows.append(dict(row=i + 1, patient_id=str(_clean(pid)), probability=round(r["probability"], 4), label=r["label"],
                                 band=r["band"], completeness=round(r["completeness"], 3),
                                 high_indicators=[x["title"] for x in r["indicators"] if x["severity"] == "high"],
                                 fields_from_note=sum(1 for v in r["field_sources"].values() if v == "note"), error=None))
            except Exception as exc:  # keep processing the rest of the file
                rows.append(dict(row=i + 1, patient_id=str(_clean(pid)), probability=None, label=None, band=None,
                                 completeness=None, high_indicators=[], fields_from_note=0, error=str(exc)))
        return rows

    # ------------------------------------------------------------------ narratives
    def narrative(self, result: dict, use_llm: bool = False, note: str | None = None) -> dict:
        if use_llm and self.llm is not None and self.llm.enabled:
            context = dict(probability=round(result["probability"], 4), label=result["label"], model=result["model"]["name"],
                           uncertainty=result.get("uncertainty"),
                           top_shap=[{k: c[k] for k in ("label", "display", "phi", "source")}
                                     for c in (result.get("shap") or {}).get("contributions", [])[:10]],
                           indicators=result.get("indicators"),
                           note_evidence=((result.get("text_evidence") or {}).get("sentences") or [])[:5],
                           entities=[{k: e[k] for k in ("label", "text", "negated")} for e in result.get("entities", [])][:40],
                           clinical_note=note)
            return dict(source="llm", model=self.llm.model, text=self.llm.summarize(context))
        return dict(source="template", model=None, text=local_summary(result))
