"""Clinical feature schema shared by preprocessing, NLP extraction, the API and the UI.

Field names follow the UCI "Bone marrow transplant: children" dataset used in the base paper
(Alawneh & Hasasneh, IAJIT 2024). Sentinel value 1e6 in the day-count columns means
"event never happened" (e.g. neutrophils never engrafted).
"""

TARGET = "survival_status"
ID_COL = "id"
SENTINEL = 1_000_000.0
SENTINEL_CUTOFF = 100_000.0

# Follow-up length is only known after the outcome and leaks the label
# (patients who died have short follow-up). Excluded from the early-detection protocol.
LEAKY_FEATURES = ["survival_time"]

# Columns in the raw CSV that are pure re-codings of other columns.
DERIVED_DROP = ["donor_age_below_35", "recipient_age_below_10", "recipient_age_int"]

YES_NO = ["no", "yes"]

FEATURES = [
    # ---- Recipient ----
    dict(name="recipient_age", label="Recipient age", type="num", unit="years", min=0, max=21, step=0.1, group="Recipient"),
    dict(name="recipient_gender", label="Recipient gender", type="cat", options=["female", "male"], group="Recipient"),
    dict(name="recipient_body_mass", label="Body mass", type="num", unit="kg", min=3, max=120, step=0.1, group="Recipient"),
    dict(name="recipient_ABO", label="Recipient ABO", type="cat", options=["0", "A", "B", "AB"], group="Recipient"),
    dict(name="recipient_rh", label="Recipient Rh", type="cat", options=["minus", "plus"], group="Recipient"),
    dict(name="recipient_CMV", label="Recipient CMV", type="cat", options=["absent", "present"], group="Recipient"),
    dict(name="disease", label="Disease", type="cat", options=["ALL", "AML", "chronic", "lymphoma", "nonmalignant"], group="Recipient"),
    dict(name="disease_group", label="Disease group", type="cat", options=["malignant", "nonmalignant"], group="Recipient", derived=True),
    dict(name="risk_group", label="Disease risk group", type="cat", options=["low", "high"], group="Recipient"),
    dict(name="tx_post_relapse", label="Transplant after relapse", type="cat", options=YES_NO, group="Recipient"),
    # ---- Donor ----
    dict(name="donor_age", label="Donor age", type="num", unit="years", min=16, max=65, step=0.1, group="Donor"),
    dict(name="donor_ABO", label="Donor ABO", type="cat", options=["0", "A", "B", "AB"], group="Donor"),
    dict(name="donor_CMV", label="Donor CMV", type="cat", options=["absent", "present"], group="Donor"),
    # ---- Compatibility ----
    dict(name="gender_match", label="Gender match", type="cat", options=["other", "female_to_male"], group="Compatibility"),
    dict(name="ABO_match", label="ABO match", type="cat", options=["matched", "mismatched"], group="Compatibility", derived=True),
    dict(name="CMV_status", label="CMV D/R status", type="num", unit="0-3", min=0, max=3, step=1, group="Compatibility", derived=True),
    dict(name="HLA_match", label="HLA match", type="cat", options=["10/10", "9/10", "8/10", "7/10"], group="Compatibility"),
    dict(name="HLA_mismatch", label="HLA mismatch flag", type="cat", options=["matched", "mismatched"], group="Compatibility"),
    dict(name="antigen", label="Antigen differences", type="num", unit="count", min=0, max=3, step=1, group="Compatibility"),
    dict(name="allel", label="Allele differences", type="num", unit="count", min=0, max=4, step=1, group="Compatibility"),
    dict(name="HLA_group_1", label="HLA difference type", type="cat",
         options=["matched", "one_antigen", "one_allel", "DRB1_cell", "two_diffs", "three_diffs", "mismatched"], group="Compatibility"),
    # ---- Graft ----
    dict(name="stem_cell_source", label="Stem cell source", type="cat", options=["bone_marrow", "peripheral_blood"], group="Graft"),
    dict(name="CD34_x1e6_per_kg", label="CD34+ dose", type="num", unit="x10^6/kg", min=0.1, max=80, step=0.01, group="Graft"),
    dict(name="CD3_x1e8_per_kg", label="CD3+ dose", type="num", unit="x10^8/kg", min=0.01, max=25, step=0.01, group="Graft"),
    dict(name="CD3_to_CD34_ratio", label="CD34/CD3 ratio", type="num", unit="ratio", min=0.1, max=100, step=0.01, group="Graft", derived=True),
    # ---- Post-transplant course ----
    dict(name="ANC_recovery", label="Neutrophil engraftment day", type="day", unit="day +", min=5, max=60, step=1, group="Post-transplant"),
    dict(name="PLT_recovery", label="Platelet engraftment day", type="day", unit="day +", min=5, max=400, step=1, group="Post-transplant"),
    dict(name="acute_GvHD_II_III_IV", label="Acute GvHD grade II-IV", type="cat", options=YES_NO, group="Post-transplant"),
    dict(name="acute_GvHD_III_IV", label="Acute GvHD grade III-IV", type="cat", options=YES_NO, group="Post-transplant"),
    dict(name="time_to_acute_GvHD_III_IV", label="Day of grade III-IV aGvHD", type="day", unit="day +", min=5, max=400, step=1, group="Post-transplant"),
    dict(name="extensive_chronic_GvHD", label="Extensive chronic GvHD", type="cat", options=YES_NO, group="Post-transplant"),
    dict(name="relapse", label="Disease relapse", type="cat", options=YES_NO, group="Post-transplant"),
    # ---- Follow-up (leaky; base-paper protocol only) ----
    dict(name="survival_time", label="Follow-up time", type="num", unit="days", min=1, max=4000, step=1, group="Follow-up", leaky=True),
]

FEATURE_MAP = {f["name"]: f for f in FEATURES}
FEATURE_NAMES = [f["name"] for f in FEATURES]
NUMERIC_FEATURES = [f["name"] for f in FEATURES if f["type"] in ("num", "day")]
DAY_FEATURES = [f["name"] for f in FEATURES if f["type"] == "day"]
CATEGORICAL_FEATURES = [f["name"] for f in FEATURES if f["type"] == "cat"]


def feature_label(name: str) -> str:
    f = FEATURE_MAP.get(name)
    return f["label"] if f else name


def input_features(protocol: str = "B"):
    """Raw input columns used by a protocol. A = base-paper (all), B = early detection (no leakage)."""
    if protocol == "A":
        return list(FEATURE_NAMES)
    return [n for n in FEATURE_NAMES if n not in LEAKY_FEATURES]


PROTOCOLS = {
    "A": dict(key="A", name="Base-paper protocol",
              description="All 36 clinical variables including follow-up time (survival_time), as in Alawneh & Hasasneh (2024). "
                          "Comparable to the paper but survival_time leaks the outcome."),
    "B": dict(key="B", name="Early-detection protocol",
              description="Leakage-free: survival_time removed. Only information available while the patient is being "
                          "monitored is used. This protocol powers the real-time application."),
}
