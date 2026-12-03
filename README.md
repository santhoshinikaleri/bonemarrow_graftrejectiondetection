# GraftGuard AI

**Early Detection of Bone Marrow Graft Rejection through Explainable Clinical Text Analysis using Large Language Models**
Batch 02 · Dept. of Information Technology, TKR College of Engineering & Technology

GraftGuard AI is an end-to-end Flask application that estimates adverse graft-outcome risk after paediatric bone-marrow
(haematopoietic stem cell) transplantation from **unstructured clinical notes and/or structured records**, and explains
every prediction. It extends the base paper *Survival Prediction of Children after Bone Marrow Transplant Using Machine
Learning Algorithms* (Alawneh & Hasasneh, IAJIT 21(3), 2024) with clinical language models, deep learning and
explainable AI.

> Research / academic decision-support prototype. Not validated for clinical use.

---

## 1. Quick start

```powershell
cd GraftGuard
pip install -r requirements.txt

# 1) train + evaluate all models (downloads Bio_ClinicalBERT on first run, ~420 MB)
python -m ml.train            # full run  (~45-60 min on a laptop CPU)
python -m ml.train --quick    # smoke test (~8 min)

# 2) start the web app
python app.py                 # http://127.0.0.1:5000
```

Optional – enable Claude (LLM extraction from free-form notes, narrative explanations, case Q&A):

```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."    # then restart python app.py
```

Everything works offline without the key (rule-based clinical NLP + template explanations).

---

## 2. What is inside

| Layer | Implementation |
|---|---|
| Dataset | UCI *Bone Marrow Transplant: Children* (187 patients, 36 variables) – the base-paper dataset (`data/bone-marrow.csv`) |
| Clinical notes | `ml/notes.py` renders each record as a realistic progress note (varied templates, synonyms, abbreviations, negations, undocumented fields, no outcome information) → `data/clinical_notes.csv` |
| Clinical NLP | `ml/nlp.py` – sentence splitting, NegEx-style negation, extraction of 30+ transplant variables with evidence spans, rejection/complication mention detection |
| Language model | `ml/text_encoder.py` – frozen **Bio_ClinicalBERT** contextual token embeddings |
| Generative LLM (optional) | `ml/llm.py` – **Claude** (`claude-opus-5`) via the Anthropic SDK with JSON-schema structured extraction, narratives and Q&A |
| Base-paper models | RF, Bagging, XGBoost, AdaBoost, Gradient Boosting, Decision Tree, KNN (+ Logistic Regression) with GridSearchCV 10-fold, paper preprocessing (mean/mode imputation, one-hot, |r|>0.7 removal, scaling) |
| Proposed deep models | `ml/models_dl.py` – **FT-Transformer**, **ClinicalBERT-AttnNet** (PCA-reduced BERT tokens → token FFN → attention pooling), **GraftFusion-Net** (tabular feature tokens cross-attend to note tokens, gated fusion, modality dropout, MC-dropout uncertainty) and **GraftGuard-Ensemble** (GraftFusion-Net + XGBoost + RF) |
| Explainability | `ml/explain.py` – Monte-Carlo permutation **Shapley values** (model-agnostic, per patient), **Integrated Gradients** and attention over note tokens, guideline-style clinical indicators (`ml/rules.py`), model consensus |
| Serving | `ml/predictor.py` – fuses form + note inputs, provenance of every value (note / Claude / form / derived / imputed) |
| Web app | `app.py` (Flask REST API + Jinja pages), `db.py` (SQLite registry), `templates/`, `static/` |

### Evaluation protocols

* **Protocol A – base-paper protocol:** all variables incl. `survival_time`. Comparable with the paper.
* **Protocol B – early-detection protocol (deployed):** `survival_time` removed. It is the follow-up length, known only
  after the outcome (patients who died have short follow-up), so it leaks the label and cannot be used for early detection.

Both report an 80/20 stratified hold-out (38 patients, as in the paper) and repeated stratified 5-fold cross-validation
(preprocessing refit inside every fold). Metrics: accuracy, precision, recall/sensitivity, specificity, F1, ROC-AUC,
PR-AUC, MCC, balanced accuracy, Brier score, confusion matrix, ROC curves.

---

## 3. Front-end features

* **Real-time assessment** – live re-analysis while typing (debounced, cancellable requests), `Ctrl+Enter` to analyse.
* **Voice dictation** of clinical notes (Web Speech API, Chrome/Edge).
* **Auto-fill** of the structured record from the note (rules or Claude) with per-field provenance badges.
* Risk **gauge**, High/Low label with borderline zone, **MC-dropout** uncertainty, **model consensus** and agreement.
* **Shapley waterfall** of the top factors; **note highlighting** by Integrated Gradients, attention or clinical entities
  (negated findings struck through); most influential words and sentences.
* Guideline **clinical indicators** (no/delayed engraftment, severe GvHD, relapse, HLA mismatch, low CD34 dose, CMV D-/R+, rejection mentions).
* **Clinical explanation** generator and **case Q&A** (Claude) with template fallback.
* **What-if simulator** – sliders for every factor, baseline vs scenario gauges, sensitivity curves, saved scenario comparison.
* **Batch screening** – CSV upload (notes and/or variables), sortable/filterable triage table, risk histogram, CSV export, template download.
* **Patient registry** – longitudinal risk timeline per patient, rising-risk and high-risk **alerts** on the dashboard.
* Printable **reports** (Save as PDF), dark mode, keyboard shortcuts (`Alt+1…7`, `Alt+H/L` samples, `Ctrl+S` save, `?` help).
* **Model performance** page – leaderboards for both protocols, base-paper comparison, ROC curves, confusion matrices,
  note-only pipeline results, global SHAP importance, NLP extraction quality, tuned hyper-parameters.

---

## 4. REST API (selection)

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/meta` | feature schema, deployed models, LLM / language-model status |
| POST | `/api/predict` | `{note, record, model, explain, use_llm}` → probability, label, uncertainty, Shapley values, note evidence, indicators |
| POST | `/api/extract` | structured variables + entities from a note |
| POST | `/api/sensitivity` | risk curve for one factor |
| POST | `/api/narrative`, `/api/ask` | clinical explanation / case Q&A |
| POST | `/api/batch` | CSV screening (`GET /api/batch/template.csv` for the template) |
| GET/POST/DELETE | `/api/patients…`, `/api/assessments…` | registry |
| GET | `/api/metrics`, `/api/stats` | evaluation results, dashboard statistics |

---

## 5. Results

Full run: 40.6 min on CPU. CV = 5-fold × 2 repeated stratified cross-validation (mean ± std, positive class = adverse
outcome). Hold-out = 80/20 stratified split, 38 patients (as in the paper, which reports a single split).

### Protocol A – base-paper protocol (with `survival_time`)

| Model | CV accuracy | CV F1 | CV ROC-AUC | CV MCC | Hold-out acc | Hold-out AUC | Paper acc / AUC |
|---|---|---|---|---|---|---|---|
| **GraftGuard-Ensemble** (proposed) | 0.917 ± 0.041 | 0.908 | **0.987 ± 0.012** | 0.836 | 0.895 | 0.980 | – |
| Random Forest | **0.941 ± 0.031** | **0.931** | 0.985 ± 0.012 | **0.885** | **0.947** | 0.958 | 0.974 / 0.969 |
| XGBoost | 0.923 ± 0.036 | 0.913 | 0.978 ± 0.018 | 0.847 | 0.895 | 0.964 | 0.947 / 0.946 |
| Bagging (DT) | 0.925 ± 0.039 | 0.913 | 0.978 ± 0.019 | 0.851 | 0.921 | 0.950 | 0.974 / 0.969 |
| Gradient Boosting | 0.925 ± 0.031 | 0.916 | 0.978 ± 0.019 | 0.855 | 0.921 | 0.930 | 0.974 / 0.969 |
| AdaBoost | 0.920 ± 0.039 | 0.909 | 0.974 ± 0.024 | 0.841 | 0.921 | 0.971 | 0.947 / 0.946 |
| Decision Tree | 0.931 ± 0.027 | 0.922 | 0.968 ± 0.026 | 0.862 | 0.921 | 0.958 | 0.947 / 0.946 |
| Logistic Regression | 0.896 ± 0.032 | 0.885 | 0.968 ± 0.024 | 0.793 | 0.921 | 0.978 | – |
| **GraftFusion-Net** (proposed) | 0.915 ± 0.040 | 0.906 | 0.940 ± 0.065 | 0.830 | 0.895 | **0.986** | – |
| **FT-Transformer** (proposed) | 0.891 ± 0.058 | 0.874 | 0.935 ± 0.048 | 0.783 | 0.789 | 0.852 | – |
| KNN | 0.677 ± 0.049 | 0.488 | 0.793 ± 0.076 | 0.376 | 0.737 | 0.863 | 0.711 / 0.673 |

### Protocol B – early-detection protocol (leakage-free, deployed in the app)

| Model | CV accuracy | CV precision | CV recall | CV specificity | CV F1 | CV ROC-AUC | CV MCC |
|---|---|---|---|---|---|---|---|
| **Gradient Boosting** (deployed default) | **0.733 ± 0.077** | 0.743 | **0.647** | 0.804 | **0.685** | **0.774 ± 0.089** | **0.465** |
| Random Forest | 0.712 ± 0.070 | **0.746** | 0.565 | 0.834 | 0.636 | 0.768 ± 0.085 | 0.421 |
| GraftGuard-Ensemble (proposed) | 0.684 ± 0.070 | 0.684 | 0.582 | 0.769 | 0.622 | 0.765 ± 0.064 | 0.363 |
| Bagging (DT) | 0.717 ± 0.074 | 0.711 | 0.641 | 0.780 | 0.668 | 0.764 ± 0.078 | 0.430 |
| XGBoost | 0.695 ± 0.063 | 0.675 | 0.629 | 0.750 | 0.647 | 0.762 ± 0.061 | 0.384 |
| AdaBoost | 0.693 ± 0.090 | 0.693 | 0.588 | 0.779 | 0.634 | 0.738 ± 0.098 | 0.378 |
| Logistic Regression | 0.660 ± 0.060 | 0.638 | 0.588 | 0.720 | 0.608 | 0.711 ± 0.052 | 0.313 |
| Decision Tree | 0.682 ± 0.051 | 0.692 | 0.553 | 0.789 | 0.609 | 0.705 ± 0.035 | 0.357 |
| GraftFusion-Net (proposed) | 0.567 ± 0.068 | 0.460 | 0.335 | 0.760 | 0.362 | 0.645 ± 0.078 | 0.100 |
| KNN | 0.634 ± 0.075 | 0.637 | 0.429 | 0.804 | 0.508 | 0.638 ± 0.082 | 0.250 |
| ClinicalBERT-AttnNet (proposed) | 0.607 ± 0.079 | 0.434 | 0.277 | **0.882** | 0.313 | 0.635 ± 0.127 | 0.181 |
| FT-Transformer (proposed) | 0.578 ± 0.058 | 0.447 | 0.406 | 0.721 | 0.418 | 0.613 ± 0.085 | 0.132 |

**Clinical NLP extraction** (30+ variables from the notes): precision 99.9 %, recall 97.8 % (misses are fields deliberately
left undocumented in the notes).
**Most influential factors** (mean |SHAP|, deployed model): relapse, platelet engraftment day, neutrophil engraftment day,
CD34+ dose, extensive chronic GvHD, donor age, recipient age.

**Interpretation.**
* With the base-paper variables the reproduction matches the paper (RF 94.1 % CV / 94.7 % hold-out accuracy vs 97.4 % on the
  paper's single split) and the proposed **GraftGuard-Ensemble reaches the highest ROC-AUC (0.987)**; GraftFusion-Net has the
  best hold-out AUC (0.986).
* Most of that accuracy comes from `survival_time`. Without it (the only honest setting for early detection) the best
  achievable performance on this dataset is ~73 % accuracy / 0.77 ROC-AUC.
* On 187 patients the deep models do **not** beat tree ensembles in the leakage-free setting; they need far more
  (real) clinical notes. Their value in the app is the multimodal note understanding and token-level explanations.

---

## 6. Limitations

* 187 paediatric patients from a single public dataset; wide confidence intervals.
* The label is post-transplant survival status (base-paper target), used as a proxy for adverse graft outcome – the
  dataset has no explicit graft-rejection label.
* Training notes are generated from structured records, so text models learn the same information as the tabular
  models; real clinical notes are needed for prospective validation.
