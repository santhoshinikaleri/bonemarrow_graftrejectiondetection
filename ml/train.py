"""End-to-end training and evaluation pipeline.

    python -m ml.train            # full run (tuning + repeated CV + deployment)
    python -m ml.train --quick    # fast smoke test

For both protocols (A = base-paper, B = leakage-free early detection) it
  1. reproduces the base paper: RF, Bagging, XGBoost, AdaBoost, GB, DT, KNN (+ LR) with GridSearchCV (10-fold),
  2. trains the proposed deep models: FT-Transformer, ClinicalBERT-AttnNet, GraftFusion-Net and an ensemble,
  3. reports an 80/20 stratified hold-out (38 test patients, as in the paper) and 5-fold x 2 repeated stratified CV.
Protocol B models are refit on all data and deployed to the Flask application.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import ARTIFACT_DIR, CLINICAL_BERT, HIGH_RISK_THRESHOLD, MAX_TEXT_TOKENS, NOTES_CSV, SEED
from .data import BMTPreprocessor, load_raw, normalise_record, records_to_frame, target
from .models_dl import TorchModel
from .nlp import ClinicalNLP
from .notes import generate_note
from .schema import FEATURE_MAP, ID_COL, PROTOCOLS, TARGET, input_features
from .text_encoder import ClinicalBERTEncoder

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))

# --------------------------------------------------------------------------- model catalogue
ML_SPECS = {
    "random_forest": ("Random Forest", RandomForestClassifier(random_state=SEED, n_jobs=1),
                      {"n_estimators": [100, 250], "max_depth": [3, 5, None], "min_samples_split": [2, 10],
                       "min_samples_leaf": [1, 2], "max_features": ["sqrt", 0.5]}),
    "bagging": ("Bagging (DT)", BaggingClassifier(estimator=DecisionTreeClassifier(random_state=SEED), random_state=SEED),
                {"n_estimators": [100, 200], "max_samples": [0.3, 0.6, 1.0], "max_features": [0.5, 1.0],
                 "estimator__max_depth": [3, None]}),
    "xgboost": ("XGBoost", XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=1, tree_method="hist"),
                {"n_estimators": [300, 1000], "max_depth": [2, 3, 4], "learning_rate": [0.03, 0.1], "subsample": [0.8, 1.0]}),
    "adaboost": ("AdaBoost", AdaBoostClassifier(random_state=SEED),
                 {"n_estimators": [50, 100, 200], "learning_rate": [0.1, 0.5, 1.0]}),
    "gradient_boosting": ("Gradient Boosting", GradientBoostingClassifier(random_state=SEED),
                          {"n_estimators": [100, 200], "max_depth": [2, 3, 5], "learning_rate": [0.05, 0.1],
                           "min_samples_leaf": [1, 2]}),
    "decision_tree": ("Decision Tree", DecisionTreeClassifier(random_state=SEED),
                      {"max_depth": [1, 2, 3, 5, 15, None], "min_samples_split": [2, 10], "min_samples_leaf": [1, 2, 5],
                       "criterion": ["gini", "entropy"]}),
    "knn": ("KNN", KNeighborsClassifier(algorithm="ball_tree"),
            {"n_neighbors": [3, 5, 7, 9, 11], "weights": ["uniform", "distance"], "p": [1, 2]}),
    "logistic_regression": ("Logistic Regression", LogisticRegression(max_iter=5000),
                            {"C": [0.01, 0.1, 1.0, 10.0]}),
}
DL_SPECS = {
    "ft_transformer": ("FT-Transformer", "ft_transformer", {}),
    "clinical_text": ("ClinicalBERT-AttnNet", "clinical_text", {}),
    "graft_fusion": ("GraftFusion-Net", "graft_fusion", {}),
}
ENSEMBLE_KEY = "ensemble"
ENSEMBLE_MEMBERS = ["graft_fusion", "xgboost", "random_forest"]

CATALOG = {
    **{k: dict(name=v[0], family="Base-paper ML", modality="structured") for k, v in ML_SPECS.items()},
    "logistic_regression": dict(name="Logistic Regression", family="Baseline", modality="structured"),
    "ft_transformer": dict(name="FT-Transformer", family="Proposed deep learning", modality="structured"),
    "clinical_text": dict(name="ClinicalBERT-AttnNet", family="Proposed LLM text model", modality="clinical note"),
    "graft_fusion": dict(name="GraftFusion-Net", family="Proposed multimodal deep learning", modality="structured + note"),
    ENSEMBLE_KEY: dict(name="GraftGuard-Ensemble", family="Proposed ensemble", modality="structured + note"),
}

# Base paper, Table 7 (all features + GridSearchCV) - hold-out of 38 patients.
PAPER_REFERENCE = {
    "random_forest": dict(accuracy=0.9737, roc_auc=0.9688),
    "bagging": dict(accuracy=0.9737, roc_auc=0.9688),
    "xgboost": dict(accuracy=0.9474, roc_auc=0.9460),
    "adaboost": dict(accuracy=0.9474, roc_auc=0.9460),
    "gradient_boosting": dict(accuracy=0.9737, roc_auc=0.9688),
    "decision_tree": dict(accuracy=0.9474, roc_auc=0.9460),
    "knn": dict(accuracy=0.7105, roc_auc=0.6733),
}

METRIC_KEYS = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "mcc", "balanced_accuracy", "brier"]


def log(msg: str):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def compute_metrics(y, p, thr: float = HIGH_RISK_THRESHOLD) -> dict:
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 0, 1)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(
        accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred, zero_division=0), specificity=tn / (tn + fp) if (tn + fp) else 0.0,
        f1=f1_score(y, pred, zero_division=0), roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
        mcc=matthews_corrcoef(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred), brier=brier_score_loss(y, p),
        confusion=[[int(tn), int(fp)], [int(fn), int(tp)]],
    )


def roc_points(y, p, n: int = 60) -> dict:
    fpr, tpr, _ = roc_curve(y, p)
    if len(fpr) > n:
        idx = np.unique(np.linspace(0, len(fpr) - 1, n).astype(int))
        fpr, tpr = fpr[idx], tpr[idx]
    return dict(fpr=np.round(fpr, 4).tolist(), tpr=np.round(tpr, 4).tolist())


def _round(d):
    if isinstance(d, dict):
        return {k: _round(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_round(v) for v in d]
    if isinstance(d, (float, np.floating)):
        return None if math.isnan(float(d)) else round(float(d), 4)
    if isinstance(d, np.integer):
        return int(d)
    return d


# --------------------------------------------------------------------------- data + notes + embeddings
def build_corpus(df: pd.DataFrame) -> list[str]:
    notes = []
    for _, row in df.iterrows():
        rec = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in row.to_dict().items()}
        notes.append(generate_note(rec, seed=int(rec[ID_COL])))
    return notes


def nlp_extraction_report(df: pd.DataFrame, notes: list[str]) -> dict:
    """Precision = correct / extracted values; recall = correct / values present in the structured record
    (some fields are deliberately left undocumented in the generated notes)."""
    nlp = ClinicalNLP()
    per_field = {f: [0, 0, 0] for f in input_features("B")}  # correct, extracted, present
    extracted = []
    for (_, row), note in zip(df.iterrows(), notes):
        truth = normalise_record({k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in row.to_dict().items()})
        ext = nlp.extract(note)["fields"]
        extracted.append(ext)
        for f in per_field:
            t = truth.get(f)
            if t is None:
                continue
            per_field[f][2] += 1
            e = ext.get(f)
            if e is None:
                continue
            per_field[f][1] += 1
            if FEATURE_MAP[f]["type"] in ("num", "day"):
                per_field[f][0] += int(abs(float(e) - float(t)) <= 0.051 + 0.002 * abs(float(t)))
            else:
                per_field[f][0] += int(e == t)
    correct = sum(v[0] for v in per_field.values())
    n_ext = sum(v[1] for v in per_field.values())
    total = sum(v[2] for v in per_field.values())
    return dict(precision=correct / n_ext, recall=correct / total, n_values=total,
                per_field={f: dict(precision=v[0] / v[1] if v[1] else None, recall=v[0] / v[2])
                           for f, v in per_field.items() if v[2]}), extracted


def bert_embeddings(notes: list[str]):
    key = hashlib.sha1(("\n\x00".join(notes) + CLINICAL_BERT + str(MAX_TEXT_TOKENS)).encode()).hexdigest()[:16]
    cache = ARTIFACT_DIR / "cache" / f"bert_{key}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["emb"].astype(np.float32), z["mask"], z["truncated"]
    enc = ClinicalBERTEncoder()
    if not enc.load():
        raise RuntimeError(f"Could not load {CLINICAL_BERT}: {enc.error}")
    log(f"Encoding {len(notes)} notes with {CLINICAL_BERT} ...")
    emb, mask, _, truncated = enc.encode(notes)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, emb=emb.astype(np.float16), mask=mask, truncated=np.array(truncated))
    return emb.astype(np.float32), mask, np.array(truncated)


# --------------------------------------------------------------------------- training helpers
def dl_train_cfg(quick: bool) -> dict:
    return dict(epochs=40, patience=10) if quick else {}


def fit_model(key, Xtr, ytr, Ttr, Mtr, params, quick):
    if key in ML_SPECS:
        est = clone(ML_SPECS[key][1]).set_params(**params.get(key, {}))
        est.fit(Xtr, ytr)
        return est
    _, arch, p = DL_SPECS[key]
    return TorchModel(arch, Xtr.shape[1], p, dl_train_cfg(quick), seed=SEED).fit(Xtr, ytr, Ttr, Mtr)


def predict_model(model, X, T, M):
    if isinstance(model, TorchModel):
        return model.predict_proba(X, T, M)
    return model.predict_proba(X)[:, 1]


def with_ensemble(probs: dict) -> dict:
    if all(k in probs for k in ENSEMBLE_MEMBERS):
        probs[ENSEMBLE_KEY] = np.mean([probs[k] for k in ENSEMBLE_MEMBERS], axis=0)
    return probs


def run_protocol(proto, df, y, notes, T, M, extracted, quick, reuse_text=None):
    log(f"==== Protocol {proto}: {PROTOCOLS[proto]['name']} ====")
    out = dict(info=PROTOCOLS[proto], holdout={}, cv={}, best_params={}, roc={}, pipeline={})
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
    pre = BMTPreprocessor(proto).fit(df.iloc[tr])
    Xtr, Xte = pre.transform(df.iloc[tr]), pre.transform(df.iloc[te])
    out["n_encoded_features"] = len(pre.feature_names)
    out["dropped_correlated"] = pre.dropped_correlated
    out["holdout_size"] = int(len(te))

    # ---- hyper-parameter tuning (GridSearchCV, 10-fold) + hold-out evaluation
    probs, models = {}, {}
    inner = StratifiedKFold(n_splits=3 if quick else 10, shuffle=True, random_state=SEED)
    for key, (name, est, grid) in ML_SPECS.items():
        t0 = time.time()
        g = {k: v[:1] for k, v in grid.items()} if quick else grid
        gs = GridSearchCV(clone(est), g, cv=inner, scoring="roc_auc", n_jobs=-1).fit(Xtr, y[tr])
        out["best_params"][key] = gs.best_params_
        models[key] = gs.best_estimator_
        probs[key] = gs.best_estimator_.predict_proba(Xte)[:, 1]
        log(f"  {name:22s} tuned (cv auc {gs.best_score_:.3f}) in {time.time() - t0:.1f}s")
    for key in DL_SPECS:
        if key == "clinical_text" and reuse_text is not None:
            probs[key] = np.array(reuse_text["holdout_probs"])
            continue
        t0 = time.time()
        models[key] = fit_model(key, Xtr, y[tr], T[tr], M[tr], {}, quick)
        probs[key] = predict_model(models[key], Xte, T[te], M[te])
        log(f"  {DL_SPECS[key][0]:22s} trained ({models[key].epochs_trained} epochs) in {time.time() - t0:.1f}s")
    with_ensemble(probs)
    for key, p in probs.items():
        out["holdout"][key] = compute_metrics(y[te], p)
        out["roc"][key] = roc_points(y[te], p)
    out["holdout_probs_text"] = probs["clinical_text"].tolist()

    # ---- note-only pipeline: rule-based NLP extraction -> structured models
    ext_df = records_to_frame([extracted[i] for i in te])
    Xnote = pre.transform(ext_df)
    for key in ("xgboost", "ft_transformer", "graft_fusion"):
        p = predict_model(models[key], Xnote, T[te], M[te])
        out["pipeline"][f"nlp_{key}"] = dict(name=f"Note only: NLP extraction -> {CATALOG[key]['name']}",
                                             **compute_metrics(y[te], p))
    log("  hold-out: " + ", ".join(f"{k}={v['accuracy']:.3f}/{v['roc_auc']:.3f}" for k, v in out["holdout"].items()))

    # ---- repeated stratified cross-validation
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=1 if quick else 2, random_state=SEED)
    folds = list(rskf.split(idx, y))[: 2 if quick else None]
    fold_metrics = {k: [] for k in list(ML_SPECS) + list(DL_SPECS) + [ENSEMBLE_KEY]}
    text_fold_probs = []
    t_cv = time.time()
    for fi, (ftr, fte) in enumerate(folds):
        fpre = BMTPreprocessor(proto).fit(df.iloc[ftr])
        Xa, Xb = fpre.transform(df.iloc[ftr]), fpre.transform(df.iloc[fte])
        fp = {}
        for key in list(ML_SPECS) + list(DL_SPECS):
            if key == "clinical_text" and reuse_text is not None:
                fp[key] = np.array(reuse_text["fold_probs"][fi])
                continue
            m = fit_model(key, Xa, y[ftr], T[ftr], M[ftr], out["best_params"], quick)
            fp[key] = predict_model(m, Xb, T[fte], M[fte])
        text_fold_probs.append(fp["clinical_text"].tolist())
        with_ensemble(fp)
        for key, p in fp.items():
            fold_metrics[key].append(compute_metrics(y[fte], p))
        log(f"  CV fold {fi + 1}/{len(folds)}  fusion auc={fold_metrics['graft_fusion'][-1]['roc_auc']:.3f} "
            f"ens auc={fold_metrics[ENSEMBLE_KEY][-1]['roc_auc']:.3f}  ({time.time() - t_cv:.0f}s)")
    for key, lst in fold_metrics.items():
        out["cv"][key] = {m: dict(mean=float(np.mean([f[m] for f in lst])), std=float(np.std([f[m] for f in lst])))
                          for m in METRIC_KEYS}
    out["cv_folds"] = len(folds)
    out["text_reuse"] = dict(holdout_probs=probs["clinical_text"].tolist(), fold_probs=text_fold_probs)
    return out


# --------------------------------------------------------------------------- deployment
def deploy(df, y, T, M, best_params, quick, cv_results):
    log("==== Deploying protocol B models (refit on all 187 patients) ====")
    pre = BMTPreprocessor("B").fit(df)
    X = pre.transform(df)
    ml_models, dl_states = {}, {}
    for key in ML_SPECS:
        ml_models[key] = fit_model(key, X, y, T, M, best_params, quick)
    for key in DL_SPECS:
        m = fit_model(key, X, y, T, M, best_params, quick)
        dl_states[key] = m.state()
        log(f"  {DL_SPECS[key][0]} refit ({m.epochs_trained} epochs)")
    joblib.dump(pre, ARTIFACT_DIR / "preprocessor.joblib")
    joblib.dump(ml_models, ARTIFACT_DIR / "ml_models.joblib")
    torch.save(dl_states, ARTIFACT_DIR / "dl_models.pt")

    ranking = sorted(cv_results, key=lambda k: (-round(cv_results[k]["roc_auc"]["mean"], 3), -cv_results[k]["accuracy"]["mean"]))
    catalog = []
    for key in ranking:
        c = cv_results[key]
        catalog.append(dict(key=key, **CATALOG[key], uses_text=key in ("clinical_text", "graft_fusion", ENSEMBLE_KEY),
                            cv_auc=c["roc_auc"]["mean"], cv_accuracy=c["accuracy"]["mean"], cv_f1=c["f1"]["mean"]))
    rf = ml_models["random_forest"]
    native = {}
    for name, imp in zip(pre.feature_names, rf.feature_importances_):
        src = BMTPreprocessor.source_feature(name)
        native[src] = native.get(src, 0.0) + float(imp)
    background = df.sample(n=min(60, len(df)), random_state=SEED)[input_features("B")]
    background.to_csv(ARTIFACT_DIR / "background.csv", index=False)
    return dict(default_model=ranking[0], ranking=ranking, catalog=catalog,
                rf_native_importance=sorted(native.items(), key=lambda kv: -kv[1]),
                encoded_features=pre.feature_names, dropped_correlated=pre.dropped_correlated)


def global_shap(sample_ids: list[int], models: list[str]) -> dict:
    from .predictor import GraftGuardPredictor
    predictor = GraftGuardPredictor(load_llm=False)
    notes = pd.read_csv(NOTES_CSV)
    raw = load_raw().set_index(ID_COL)
    out = {}
    for key in models:
        acc: dict[str, list] = {}
        t0 = time.time()
        for pid in sample_ids:
            rec = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in raw.loc[pid].to_dict().items()}
            note = notes.loc[notes[ID_COL] == pid, "note"].iloc[0]
            res = predictor.predict(rec, note, model_key=key, explain=True, text_explain=False, n_perm=10,
                                    use_note_fields=False, consensus=False)
            for c in res["shap"]["contributions"]:
                acc.setdefault(c["feature"], []).append(abs(c["phi"]))
        out[key] = sorted(((f, float(np.mean(v))) for f, v in acc.items()), key=lambda kv: -kv[1])
        log(f"  global SHAP for {key} over {len(sample_ids)} patients in {time.time() - t0:.0f}s")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    if os.name == "nt":  # keep Windows awake while this process trains (released automatically on exit)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw()
    y = target(df)
    log(f"Loaded {len(df)} patients, {int(y.sum())} adverse outcomes ({y.mean():.1%})")
    notes = build_corpus(df)
    pd.DataFrame({ID_COL: df[ID_COL], TARGET: y, "note": notes}).to_csv(NOTES_CSV, index=False)
    nlp_report, extracted = nlp_extraction_report(df, notes)
    log(f"Rule-based NLP extraction precision {nlp_report['precision']:.4f}, recall {nlp_report['recall']:.4f} "
        f"over {nlp_report['n_values']} values")
    T, M, truncated = bert_embeddings(notes)
    log(f"Token embeddings {T.shape}; max note length {int(M.sum(1).max())} tokens; truncated notes {int(truncated.sum())}")

    results = {}
    results["B"] = run_protocol("B", df, y, notes, T, M, extracted, args.quick)
    results["A"] = run_protocol("A", df, y, notes, T, M, extracted, args.quick, reuse_text=results["B"]["text_reuse"])
    for r in results.values():
        r.pop("text_reuse", None)
        r.pop("holdout_probs_text", None)

    dep = deploy(df, y, T, M, results["B"]["best_params"], args.quick, results["B"]["cv"])
    deploy_info = dict(protocol="B", default_model=dep["default_model"], threshold=HIGH_RISK_THRESHOLD,
                       models=dep["catalog"], input_features=input_features("B"), encoded_features=dep["encoded_features"],
                       bert_model=CLINICAL_BERT, text_max_len=MAX_TEXT_TOKENS, quick=args.quick,
                       trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    (ARTIFACT_DIR / "deploy.json").write_text(json.dumps(_round(deploy_info), indent=1))

    rng = np.random.default_rng(SEED)
    sample_ids = [int(i) for i in rng.choice(df[ID_COL].values, size=8 if args.quick else 40, replace=False)]
    shap_models = list(dict.fromkeys([dep["default_model"], "graft_fusion", "xgboost"]))
    importance = global_shap(sample_ids, shap_models)

    metrics = dict(
        dataset=dict(name="UCI Bone Marrow Transplant: Children", n_patients=int(len(df)), n_adverse=int(y.sum()),
                     n_raw_features=len(input_features("A")), notes_generated=len(notes),
                     max_note_tokens=int(M.sum(1).max()), truncated_notes=int(truncated.sum())),
        protocols=results, paper_reference=PAPER_REFERENCE, catalog=CATALOG, nlp_extraction=nlp_report,
        deployment=dict(default_model=dep["default_model"], ranking=dep["ranking"],
                        dropped_correlated=dep["dropped_correlated"]),
        global_importance=dict(shap=importance, rf_native=dep["rf_native_importance"]),
        quick=args.quick, runtime_seconds=time.time() - t_start,
        trained_at=deploy_info["trained_at"],
    )
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(_round(metrics), indent=1))
    log(f"Done in {(time.time() - t_start) / 60:.1f} min. Default model: {dep['default_model']}")


if __name__ == "__main__":
    main()
