"""Clinical-narrative generation.

No public corpus pairs bone-marrow transplant clinical notes with outcome labels, so every
structured record of the UCI BMT dataset is rendered into a realistic, varied free-text
post-transplant progress note (different templates, synonyms, abbreviations, negations,
section order and undocumented fields). The notes never mention the outcome or the
follow-up length, so text models cannot shortcut the label.
"""
from __future__ import annotations

import math

import numpy as np

from .schema import SENTINEL_CUTOFF


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _fmt(v: float, nd: int = 1) -> str:
    s = f"{v:.{nd}f}".rstrip("0").rstrip(".")
    return s or "0"


def _abo(v: str) -> str:
    return "O" if v == "0" else v


DISEASE_TEXT = {
    "ALL": ["acute lymphoblastic leukemia (ALL)", "B-cell acute lymphoblastic leukaemia (ALL)", "ALL"],
    "AML": ["acute myeloid leukemia (AML)", "AML"],
    "chronic": ["chronic myeloid leukemia (CML)", "chronic leukemia"],
    "lymphoma": ["lymphoma", "non-Hodgkin lymphoma"],
    "nonmalignant": ["a non-malignant hematological disorder", "non-malignant disease"],
}

HLA_GROUP_TEXT = {
    "matched": "fully matched at HLA group 1",
    "one_antigen": "single antigen difference in HLA group 1",
    "one_allel": "single allele difference in HLA group 1",
    "DRB1_cell": "DRB1 cell difference",
    "two_diffs": "two HLA group 1 differences",
    "three_diffs": "three HLA group 1 differences",
    "mismatched": "HLA group 1 mismatched",
}


def generate_note(r: dict, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    pick = lambda xs: xs[int(rng.integers(len(xs)))]  # noqa: E731
    g = lambda k: None if _missing(r.get(k)) else r.get(k)  # noqa: E731

    lines = [pick(["POST-TRANSPLANT FOLLOW-UP NOTE", "HSCT CLINIC PROGRESS NOTE", "BMT UNIT - CLINICAL SUMMARY"])]

    # ---------------- history
    hist = []
    age, sex, mass = g("recipient_age"), g("recipient_gender"), g("recipient_body_mass")
    if age is not None:
        age_txt = f"{max(1, round(age * 12))}-month-old" if age < 1 else f"{_fmt(age)}-year-old"
    else:
        age_txt = "Pediatric"
    sex_txt = {"male": pick(["male", "boy"]), "female": pick(["female", "girl"])}.get(sex, "patient")
    mass_txt = f" ({_fmt(mass)} kg)" if mass is not None else ""
    dis = g("disease")
    dis_txt = pick(DISEASE_TEXT[dis]) if dis in DISEASE_TEXT else "a hematological disorder"
    hist.append(f"{age_txt} {sex_txt}{mass_txt} with {dis_txt}, status post unrelated-donor allogeneic HSCT.")
    rg = g("risk_group")
    if rg == "high":
        hist.append(pick(["High-risk disease.", "Disease risk group: high."]))
    elif rg == "low":
        hist.append(pick(["Standard-risk disease.", "Disease risk group: low."]))
    txr = g("tx_post_relapse")
    if txr == "yes":
        hist.append(pick(["Transplant performed after disease relapse.", "HSCT undertaken following relapse of the primary disease."]))
    elif txr == "no" and rng.random() < 0.7:
        hist.append("Transplant was not performed after relapse.")
    lines.append(pick(["History: ", "HPI: ", "Background: "]) + " ".join(hist))

    # ---------------- donor / compatibility
    donor = []
    dage = g("donor_age")
    if dage is not None:
        donor.append(pick([f"Graft from a {dage:.1f}-year-old unrelated donor.",
                           f"Donor is a {dage:.1f}-year-old unrelated volunteer.",
                           f"Unrelated donor, age {dage:.1f} years."]))
    if g("gender_match") == "female_to_male":
        donor.append("Female donor to male recipient.")
    elif g("gender_match") == "other" and rng.random() < 0.5:
        donor.append("Gender combination: other (not female-to-male).")
    rabo, rrh, dabo = g("recipient_ABO"), g("recipient_rh"), g("donor_ABO")
    if rabo or dabo:
        rh = {"plus": " Rh+", "minus": " Rh-"}.get(rrh, "")
        rtxt = f"{_abo(rabo)}{rh}" if rabo else "not documented"
        dtxt = _abo(dabo) if dabo else "not documented"
        match = ""
        if rabo and dabo:
            match = " (ABO-matched)" if rabo == dabo else " (ABO-mismatched)"
        donor.append(pick([f"Blood group: recipient {rtxt}, donor {dtxt}{match}.",
                           f"Recipient ABO {rtxt}; donor ABO {dtxt}{match}."]))
    dcmv, rcmv = g("donor_CMV"), g("recipient_CMV")
    sign = {"present": "+", "absent": "-"}
    word = {"present": "positive", "absent": "negative"}
    if dcmv and rcmv and rng.random() < 0.5:
        donor.append(f"CMV serostatus D{sign[dcmv]}/R{sign[rcmv]}.")
    elif dcmv or rcmv:
        donor.append(f"Donor CMV {word.get(dcmv, 'not documented')}; recipient CMV {word.get(rcmv, 'not documented')}.")
    hla = g("HLA_match")
    if hla:
        s = f"HLA match {hla}"
        a, l = g("antigen"), g("allel")
        if a is not None and l is not None:
            s += f" with {int(a)} antigen and {int(l)} allele differences"
        grp = g("HLA_group_1")
        if grp in HLA_GROUP_TEXT:
            s += f" ({HLA_GROUP_TEXT[grp]})"
        donor.append(s + ".")
    hm = g("HLA_mismatch")
    if hm:
        donor.append(f"HLA mismatch flag: {'positive' if hm == 'mismatched' else 'negative'}.")
    rng.shuffle(donor)
    lines.append(pick(["Donor/HLA: ", "Donor and compatibility: "]) + " ".join(donor))

    # ---------------- graft
    graft = []
    src = g("stem_cell_source")
    if src == "peripheral_blood":
        graft.append(pick(["Stem cell source: peripheral blood stem cells (PBSC).", "Graft source: mobilized peripheral blood stem cells."]))
    elif src == "bone_marrow":
        graft.append(pick(["Stem cell source: bone marrow harvest.", "Graft source: unmanipulated bone marrow."]))
    cd34, cd3, ratio = g("CD34_x1e6_per_kg"), g("CD3_x1e8_per_kg"), g("CD3_to_CD34_ratio")
    if cd34 is not None:
        graft.append(f"CD34+ dose {cd34:.2f} x10^6/kg.")
    if cd3 is not None:
        graft.append(f"CD3+ dose {cd3:.2f} x10^8/kg" + (f" (CD34/CD3 ratio {ratio:.2f})." if ratio is not None else "."))
    else:
        graft.append("CD3+ dose not reported.")
    lines.append("Graft: " + " ".join(graft))

    # ---------------- post-transplant course
    course = []
    anc = g("ANC_recovery")
    if anc is not None:
        if anc >= SENTINEL_CUTOFF:
            course.append(pick(["No neutrophil engraftment to date; ANC remains < 0.5 x10^9/L.",
                                "Neutrophil engraftment has not been achieved."]))
        else:
            d = int(anc)
            delayed = " - delayed" if d > 21 else ""
            course.append(pick([f"Neutrophil engraftment (ANC > 0.5 x10^9/L) achieved on day +{d}{delayed}.",
                                f"ANC recovery on day +{d}{delayed}.",
                                f"Neutrophils engrafted by day +{d}{delayed}."]))
    plt = g("PLT_recovery")
    if plt is not None:
        if plt >= SENTINEL_CUTOFF:
            course.append(pick(["Platelet engraftment not achieved; remains transfusion dependent.",
                                "No platelet recovery yet."]))
        else:
            d = int(plt)
            course.append(pick([f"Platelet engraftment (> 50 x10^9/L) on day +{d}.", f"Platelets recovered on day +{d}."]))
    a2, a3, t3 = g("acute_GvHD_II_III_IV"), g("acute_GvHD_III_IV"), g("time_to_acute_GvHD_III_IV")
    if a3 == "yes":
        when = f" on day +{int(t3)}" if t3 is not None and t3 < SENTINEL_CUTOFF else ""
        course.append(pick([f"Developed grade III-IV acute GvHD{when}.",
                            f"Severe acute graft-versus-host disease (grade III-IV) diagnosed{when}."]))
    elif a2 == "yes":
        course.append(pick(["Acute GvHD grade II, responded to steroids.", "Grade II acute GvHD documented."]))
    elif a2 == "no":
        course.append(pick(["No acute GvHD observed.", "Negative for acute graft-versus-host disease."]))
    cg = g("extensive_chronic_GvHD")
    if cg == "yes":
        course.append(pick(["Extensive chronic GvHD present.", "Diagnosed with extensive chronic graft-versus-host disease."]))
    elif cg == "no":
        course.append("No signs of extensive chronic GvHD.")
    else:
        course.append("Chronic GvHD assessment pending.")
    rel = g("relapse")
    if rel == "yes":
        course.append(pick(["Disease relapse confirmed.", "Evidence of relapse on restaging."]))
    elif rel == "no":
        course.append(pick(["Remains in remission, no evidence of relapse.", "No relapse detected."]))
    lines.append(pick(["Post-transplant course: ", "Course: "]) + " ".join(course))

    lines.append(pick(["Plan: continue immunosuppression and routine post-transplant monitoring.",
                       "Plan: weekly CBC, chimerism studies and GvHD surveillance.",
                       "Plan: continue supportive care and scheduled follow-up."]))
    return "\n".join(lines)
