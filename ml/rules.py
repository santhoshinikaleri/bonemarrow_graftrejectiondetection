"""Transparent, guideline-style graft-failure / rejection indicators.

These are shown next to the model output so clinicians can see well-known risk signals
independently of the machine-learning prediction. Thresholds are conservative, commonly
cited HSCT monitoring cut-offs and are meant as prompts for review, not diagnoses.
"""
from .schema import SENTINEL_CUTOFF


def _day(v):
    return None if v is None else float(v)


def clinical_indicators(r: dict) -> list[dict]:
    out = []

    def add(key, title, detail, severity, category):
        out.append(dict(key=key, title=title, detail=detail, severity=severity, category=category))

    anc = _day(r.get("ANC_recovery"))
    if anc is not None:
        if anc >= SENTINEL_CUTOFF:
            add("anc_fail", "No neutrophil engraftment",
                "ANC has not recovered - primary graft failure / rejection must be excluded (chimerism, marrow biopsy).",
                "high", "engraftment")
        elif anc > 28:
            add("anc_delay", "Delayed neutrophil engraftment",
                f"Neutrophil engraftment on day +{anc:.0f} (> day +28) suggests poor graft function.", "high", "engraftment")
        elif anc > 21:
            add("anc_slow", "Slow neutrophil engraftment",
                f"Neutrophil engraftment on day +{anc:.0f} (> day +21).", "moderate", "engraftment")

    plt = _day(r.get("PLT_recovery"))
    if plt is not None:
        if plt >= SENTINEL_CUTOFF:
            add("plt_fail", "No platelet engraftment",
                "Platelet recovery not achieved - persistent transfusion dependence, consider secondary graft failure.",
                "high", "engraftment")
        elif plt > 60:
            add("plt_delay", "Delayed platelet engraftment",
                f"Platelet engraftment on day +{plt:.0f} (> day +60).", "moderate", "engraftment")

    if r.get("acute_GvHD_III_IV") == "yes":
        t = _day(r.get("time_to_acute_GvHD_III_IV"))
        when = f" at day +{t:.0f}" if t is not None and t < SENTINEL_CUTOFF else ""
        add("agvhd_severe", "Severe acute GvHD (grade III-IV)",
            f"Grade III-IV acute graft-versus-host disease{when}; strongly associated with transplant-related mortality.",
            "high", "gvhd")
    elif r.get("acute_GvHD_II_III_IV") == "yes":
        add("agvhd", "Acute GvHD grade II", "Clinically significant acute GvHD requiring systemic therapy.", "moderate", "gvhd")

    if r.get("extensive_chronic_GvHD") == "yes":
        add("cgvhd", "Extensive chronic GvHD", "Extensive chronic GvHD present.", "high", "gvhd")

    if r.get("relapse") == "yes":
        add("relapse", "Disease relapse", "Relapse of the underlying disease after transplant.", "high", "relapse")

    hla = r.get("HLA_match")
    if hla in ("8/10", "7/10"):
        add("hla_major", f"HLA {hla} match", "Two or more HLA mismatches increase graft rejection and GvHD risk.", "high", "hla")
    elif hla == "9/10":
        add("hla_minor", "HLA 9/10 match", "Single HLA mismatch.", "moderate", "hla")

    cd34 = r.get("CD34_x1e6_per_kg")
    if cd34 is not None and cd34 < 3:
        add("cd34_low", "Low CD34+ cell dose",
            f"CD34+ dose {cd34:.2f} x10^6/kg (< 3 x10^6/kg) is linked to delayed engraftment and graft failure.",
            "moderate", "graft")

    if r.get("donor_CMV") == "absent" and r.get("recipient_CMV") == "present":
        add("cmv_mismatch", "CMV D-/R+ serostatus", "Seropositive recipient with seronegative donor: higher CMV reactivation risk.",
            "moderate", "infection")

    if r.get("tx_post_relapse") == "yes":
        add("tx_relapse", "Transplant after relapse", "Transplant performed after disease relapse.", "moderate", "relapse")
    if r.get("risk_group") == "high":
        add("risk_high", "High-risk disease", "Underlying disease classified as high risk.", "moderate", "disease")
    if r.get("ABO_match") == "mismatched":
        add("abo", "ABO mismatch", "ABO-incompatible graft: watch for delayed red-cell engraftment / haemolysis.", "low", "graft")

    order = {"high": 0, "moderate": 1, "low": 2}
    return sorted(out, key=lambda x: order[x["severity"]])
