"""Rule-based clinical NLP: section-aware sentence splitting, NegEx-style negation detection and
extraction of structured transplant variables (with character-level evidence spans) from free text.

This is the offline extractor. When an Anthropic API key is configured the LLM extractor in
``ml.llm`` can be used instead for heavily free-form notes.
"""
from __future__ import annotations

import re

from .data import normalise_record
from .schema import SENTINEL

I = re.I

NEG_PRE = re.compile(r"\b(no|not|without|denies|denied|negative for|absence of|free of|ruled out|never|"
                     r"failed to|fails to|yet to|has not|have not|had not)\b", I)
NEG_POST = re.compile(r"\b(not (?:been |yet )?(?:achieved|observed|seen|present|detected|documented|identified|reached)|"
                      r"absent|ruled out|negative|none|nil)\b", I)
CONTRAST = re.compile(r"\b(?:but|however|although|though|except|and|while|whereas|which)\b|,")
POST_STOP = re.compile(r"\b(?:but|however|and|while|whereas|which)\b|,|;", I)

DAY = re.compile(r"\b(?:day\s*\+?|d\s*\+)\s*(\d{1,3})", I)
AGE = re.compile(r"(\d{1,2}(?:\.\d+)?)\s*[- ]?\s*(years?|yrs?|months?|mos?)[- ]?old|(\d{1,2}(?:\.\d+)?)\s*(?:y/?o|y\.o\.)(?![a-z])", I)
AGE_ALT = re.compile(r"\bage[:\s]+(\d{1,2}(?:\.\d+)?)\s*(years?|yrs?|months?)?", I)
SEX = re.compile(r"\b(male|boy|female|girl)\b", I)
SEX_ABBR = re.compile(r"^\s*,?\s*(M|F)\b")
MASS = re.compile(r"(\d{1,3}(?:\.\d+)?)\s?kg\b", I)
DONOR_WORD = re.compile(r"(?<!-)\bdonor\b", I)

DISEASES = [
    ("ALL", re.compile(r"acute lymphoblastic leuk\w*|\bALL\b")),
    ("AML", re.compile(r"acute myeloid leuk\w*|\bAML\b")),
    ("chronic", re.compile(r"chronic (?:myeloid |myelogenous |lymphocytic )?leuk\w*|\bCML\b")),
    ("lymphoma", re.compile(r"lymphoma", I)),
    ("nonmalignant", re.compile(r"non-?malignant|aplastic an\w*|marrow failure|thalass\w*|sickle cell|fanconi", I)),
]
RISK_HIGH = re.compile(r"disease risk group:?\s*high|\bhigh[- ]risk\b(?!\s+(?:of|for))", I)
RISK_LOW = re.compile(r"disease risk group:?\s*low|\b(?:standard|low)[- ]risk\b(?!\s+(?:of|for))", I)
TX_RELAPSE = re.compile(r"(?:transplant\w*|HSCT|BMT)\b[^.;]*?\b(?:after|following|post)[- ](?:disease )?relapse", I)

REC_ABO = re.compile(r"[Rr]ecipient(?:\s+(?:blood group|ABO))?[:\s]+(AB|A|B|O|0)(?![A-Za-z])")
DON_ABO = re.compile(r"[Dd]onor(?:\s+(?:blood group|ABO))?[:\s]+(AB|A|B|O|0)(?![A-Za-z])")
REC_RH = re.compile(r"[Rr]ecipient[^.;,]*?\bRh\s*(\+|-|positive|negative|pos|neg)")

CMV_DR = re.compile(r"\bD\s*([+-])\s*/\s*R\s*([+-])")
DON_CMV = re.compile(r"donor\s+CMV\s*(?:status|serostatus)?[:\s]*(positive|negative|present|absent|\+|-)", I)
REC_CMV = re.compile(r"recipient\s+CMV\s*(?:status|serostatus)?[:\s]*(positive|negative|present|absent|\+|-)", I)

GENDER_F2M = re.compile(r"female[- ]donor (?:to|into|for) (?:a )?male|female[- ]to[- ]male", I)
GENDER_OTHER = re.compile(r"gender combination:?\s*other", I)

HLA_MATCH = re.compile(r"\b(10|9|8|7)\s*/\s*10\b")
ANTIGEN = re.compile(r"\b(\d)\s+antigen", I)
ALLELE = re.compile(r"\b(\d)\s+allel(?:e|ic)?", I)
HLA_FLAG = re.compile(r"HLA[- ]mismatch(?:\s+flag)?\s*[:=]?\s*(positive|present|yes|negative|absent|no)", I)
HLA_GROUPS = [
    ("DRB1_cell", re.compile(r"DRB1", I)),
    ("three_diffs", re.compile(r"three (?:HLA )?(?:group 1 )?differences", I)),
    ("two_diffs", re.compile(r"two (?:HLA )?(?:group 1 )?differences", I)),
    ("one_antigen", re.compile(r"(?:single|one) antigen difference", I)),
    ("one_allel", re.compile(r"(?:single|one) allele difference", I)),
    ("mismatched", re.compile(r"group 1 mismatched", I)),
    ("matched", re.compile(r"fully matched", I)),
]

PBSC = re.compile(r"peripheral blood(?: stem cells?)?|\bPBSCT?s?\b", I)
BM_SRC = re.compile(r"bone marrow (?:harvest|graft)\b|unmanipulated bone marrow|received\s+(?:\w+\s+){0,2}bone marrow|"
                    r"(?:source|graft)\s*:?\s*(?:\w+\s+)?bone marrow\b", I)

CD34 = re.compile(r"CD34\+?\s*(?:cell\s*)?(?:dose|count)?\s*(?:of|:|=)?\s*(\d+(?:\.\d+)?)\s*(?:x|×|\*)\s*10\^?6", I)
CD3 = re.compile(r"CD3\+?(?![\d/])\s*(?:cell\s*)?(?:dose|count)?\s*(?:of|:|=)?\s*(\d+(?:\.\d+)?)\s*(?:x|×|\*)\s*10\^?8", I)
RATIO = re.compile(r"CD34\s*/\s*CD3\s*ratio\s*(?:of|:|=)?\s*(\d+(?:\.\d+)?)", I)

ANC_ANCHOR = re.compile(r"\b(?:neutrophil\w*|ANC)\b[^.;]*?\b(engraft\w*|recover\w*)", I)
PLT_ANCHOR = re.compile(r"\b(?:platelet\w*|PLT)\b[^.;]*?\b(engraft\w*|recover\w*)", I)
GVHD = r"(?:GvHD|GVHD|graft[- ]versus[- ]host(?: disease)?)"
AGVHD = re.compile(r"\bacute\s+(?:\w+\s+)?" + GVHD + r"|" + GVHD + r"[^.;]{0,20}\bacute\b|\baGvHD\b", I)
CGVHD = re.compile(r"\bchronic\s+(?:\w+\s+)?" + GVHD + r"|\bcGvHD\b", I)
GRADE = re.compile(r"\b(?:grade|gr\.?)\s*((?:IV|III|II|I|[1-4])(?:\s*[-–]\s*(?:IV|III|II|I|[1-4]))?)(?![a-z])", I)
RELAPSE = re.compile(r"\b(relaps\w*|recurren\w*)", I)
REMISSION = re.compile(r"\bremission\b", I)
PENDING = re.compile(r"pending|not (?:yet )?assessed|to be assessed|unknown", I)

MENTIONS = [
    ("Graft rejection / failure", "rejection", re.compile(r"graft (?:rejection|failure)|rejection of (?:the )?graft", I)),
    ("Chimerism loss", "rejection", re.compile(r"(?:loss of|declining|falling|decreasing|mixed) (?:donor )?chimerism", I)),
    ("Pancytopenia", "hematologic", re.compile(r"pancytopeni\w*", I)),
    ("Transfusion dependence", "hematologic", re.compile(r"transfusion[- ]dependen\w*", I)),
    ("Fever", "symptom", re.compile(r"\bfever\w*|\bfebrile\b", I)),
    ("Rash", "symptom", re.compile(r"\brash\w*", I)),
    ("Diarrhea", "symptom", re.compile(r"diarrh\w*", I)),
    ("Jaundice", "symptom", re.compile(r"jaundice|hyperbilirubin\w*", I)),
    ("Mucositis", "symptom", re.compile(r"mucositis", I)),
    ("Infection / sepsis", "infection", re.compile(r"\bsepsis\b|bacter(?:a)?emia|\binfection\w*", I)),
    ("CMV reactivation", "infection", re.compile(r"CMV (?:reactivation|viremia|viraemia|disease)", I)),
    ("VOD / SOS", "complication", re.compile(r"veno-?occlusive|\bVOD\b|\bSOS\b", I)),
    ("Steroid-refractory", "gvhd", re.compile(r"steroid[- ]refractory", I)),
]


def split_sentences(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for m in re.finditer(r"\.(?=\s|$)|;|\n", text):
        seg = text[start:m.end()]
        if seg.strip():
            lead = len(seg) - len(seg.lstrip())
            spans.append((start + lead, m.end()))
        start = m.end()
    if text[start:].strip():
        seg = text[start:]
        spans.append((start + len(seg) - len(seg.lstrip()), len(text)))
    return spans


def is_negated(sentence: str, rel_start: int, rel_end: int, pre: int = 45, post: int = 40) -> bool:
    before = CONTRAST.split(sentence[max(0, rel_start - pre):rel_start])[-1]
    after = POST_STOP.split(sentence[rel_end:rel_end + post])[0]
    return bool(NEG_PRE.search(before) or NEG_POST.search(after))


def near_donor(sentence: str, start: int, end: int) -> bool:
    return DONOR_WORD.search(sentence[max(0, start - 25):end + 25]) is not None


class ClinicalNLP:
    def extract(self, text: str) -> dict:
        text = text or ""
        fields: dict = {}
        entities: list[dict] = []

        def ent(field, value, start, end, category, negated=False, label=None):
            entities.append(dict(field=field, value=value, start=start, end=end, text=text[start:end],
                                 category=category, negated=negated, label=label or field))

        def setf(field, value, start, end, category, negated=False, label=None):
            if field not in fields:
                fields[field] = value
                ent(field, value, start, end, category, negated, label)

        for s0, s1 in split_sentences(text):
            s = text[s0:s1]
            # "unrelated-donor HSCT" in a recipient sentence is not a donor statement
            has_donor = re.search(r"(?<!-)\bdonor\b", s, I) is not None

            # ---- ages, sex, body mass
            m = AGE.search(s) or AGE_ALT.search(s)
            if m:
                groups = m.groups()
                val = float(groups[0] if groups[0] is not None else groups[2])
                unit = (groups[1] or "year").lower()
                if unit.startswith("mo"):
                    val = round(val / 12.0, 2)
                if near_donor(s, m.start(), m.end()):
                    setf("donor_age", val, s0 + m.start(), s0 + m.end(), "donor", label="Donor age")
                else:
                    setf("recipient_age", val, s0 + m.start(), s0 + m.end(), "demographic", label="Recipient age")
                    ab = SEX_ABBR.match(s[m.end():])
                    if ab:
                        setf("recipient_gender", "male" if ab.group(1) == "M" else "female", s0 + m.end() + ab.start(1),
                             s0 + m.end() + ab.end(1), "demographic", label="Gender")
                    else:
                        sx = SEX.search(s, m.end(), m.end() + 20) or SEX.search(s)
                        if sx and not near_donor(s, sx.start(), sx.end()):
                            g = "male" if sx.group(1).lower() in ("male", "boy") else "female"
                            setf("recipient_gender", g, s0 + sx.start(), s0 + sx.end(), "demographic", label="Gender")
            for mm in MASS.finditer(s):
                if not near_donor(s, mm.start(), mm.end()):
                    setf("recipient_body_mass", float(mm.group(1)), s0 + mm.start(), s0 + mm.end(), "demographic", label="Body mass")
                    break

            # ---- disease, risk, transplant after relapse
            for key, rx in DISEASES:
                dm = rx.search(s)
                if dm:
                    setf("disease", key, s0 + dm.start(), s0 + dm.end(), "disease", label="Disease")
                    break
            for rx, val in ((RISK_HIGH, "high"), (RISK_LOW, "low")):
                rm = rx.search(s)
                if rm:
                    setf("risk_group", val, s0 + rm.start(), s0 + rm.end(), "disease", label="Risk group")
            tx = TX_RELAPSE.search(s)
            if tx:
                neg = is_negated(s, tx.start(), tx.end(), pre=10) or re.search(r"\bnot\b", s[tx.start():tx.end()], I) is not None
                setf("tx_post_relapse", "no" if neg else "yes", s0 + tx.start(), s0 + tx.end(), "relapse", neg,
                     label="Transplant after relapse")

            # ---- blood groups
            for rx, field in ((REC_ABO, "recipient_ABO"), (DON_ABO, "donor_ABO")):
                bm = rx.search(s)
                if bm:
                    setf(field, "0" if bm.group(1) in ("O", "0") else bm.group(1), s0 + bm.start(1), s0 + bm.end(1),
                         "compatibility", label=field.replace("_", " "))
            rh = REC_RH.search(s)
            if rh:
                v = "plus" if rh.group(1).lower() in ("+", "positive", "pos") else "minus"
                setf("recipient_rh", v, s0 + rh.start(1) - 2, s0 + rh.end(1), "compatibility", label="Rh")

            # ---- CMV
            cm = CMV_DR.search(s)
            if cm and "CMV" in s.upper():
                pm = {"+": "present", "-": "absent"}
                setf("donor_CMV", pm[cm.group(1)], s0 + cm.start(), s0 + cm.end(), "infection", label="Donor CMV")
                setf("recipient_CMV", pm[cm.group(2)], s0 + cm.start(), s0 + cm.end(), "infection", label="Recipient CMV")
            for rx, field in ((DON_CMV, "donor_CMV"), (REC_CMV, "recipient_CMV")):
                xm = rx.search(s)
                if xm:
                    v = "present" if xm.group(1).lower() in ("positive", "present", "+") else "absent"
                    setf(field, v, s0 + xm.start(), s0 + xm.end(), "infection", label=field.replace("_", " "))

            # ---- gender match
            gm = GENDER_F2M.search(s)
            if gm:
                neg = is_negated(s, gm.start(), gm.end(), pre=12)
                setf("gender_match", "other" if neg else "female_to_male", s0 + gm.start(), s0 + gm.end(), "compatibility", neg,
                     label="Gender match")
            go = GENDER_OTHER.search(s)
            if go:
                setf("gender_match", "other", s0 + go.start(), s0 + go.end(), "compatibility", label="Gender match")

            # ---- HLA
            if re.search(r"\bHLA\b", s, I):
                hm = HLA_MATCH.search(s)
                if hm:
                    setf("HLA_match", f"{hm.group(1)}/10", s0 + hm.start(), s0 + hm.end(), "hla", label="HLA match")
                am = ANTIGEN.search(s)
                if am:
                    setf("antigen", float(am.group(1)), s0 + am.start(), s0 + am.end(), "hla", label="Antigen differences")
                lm = ALLELE.search(s)
                if lm:
                    setf("allel", float(lm.group(1)), s0 + lm.start(), s0 + lm.end(), "hla", label="Allele differences")
                for key, rx in HLA_GROUPS:
                    gm2 = rx.search(s)
                    if gm2:
                        setf("HLA_group_1", key, s0 + gm2.start(), s0 + gm2.end(), "hla", label="HLA difference type")
                        break
                fm = HLA_FLAG.search(s)
                if fm:
                    v = "mismatched" if fm.group(1).lower() in ("positive", "present", "yes") else "matched"
                    setf("HLA_mismatch", v, s0 + fm.start(), s0 + fm.end(), "hla", label="HLA mismatch flag")

            # ---- graft
            pm_ = PBSC.search(s)
            bm_ = BM_SRC.search(s)
            if pm_:
                setf("stem_cell_source", "peripheral_blood", s0 + pm_.start(), s0 + pm_.end(), "graft", label="Stem cell source")
            elif bm_:
                setf("stem_cell_source", "bone_marrow", s0 + bm_.start(), s0 + bm_.end(), "graft", label="Stem cell source")
            for rx, field, label in ((CD34, "CD34_x1e6_per_kg", "CD34+ dose"), (CD3, "CD3_x1e8_per_kg", "CD3+ dose"),
                                     (RATIO, "CD3_to_CD34_ratio", "CD34/CD3 ratio")):
                dm2 = rx.search(s)
                if dm2:
                    setf(field, float(dm2.group(1)), s0 + dm2.start(), s0 + dm2.end(), "graft", label=label)

            # ---- engraftment
            for rx, field, label in ((ANC_ANCHOR, "ANC_recovery", "Neutrophil engraftment"),
                                     (PLT_ANCHOR, "PLT_recovery", "Platelet engraftment")):
                em = rx.search(s)
                if em:
                    neg = is_negated(s, em.start(1), em.end())
                    dy = DAY.search(s, em.start())
                    if neg:
                        setf(field, SENTINEL, s0 + em.start(), s0 + em.end(), "engraftment", True, label=label + " (not achieved)")
                    elif dy:
                        setf(field, float(dy.group(1)), s0 + em.start(), s0 + dy.end(), "engraftment", label=label)

            # ---- acute GvHD
            am2 = AGVHD.search(s)
            if am2:
                neg = is_negated(s, am2.start(), am2.end())
                gr = GRADE.search(s)
                a2 = a3 = None
                if neg:
                    a2 = a3 = "no"
                elif gr:
                    tok = gr.group(1).upper()
                    if "III" in tok or "IV" in tok or "3" in tok or "4" in tok:
                        a2 = a3 = "yes"
                    elif tok in ("II", "2") or tok.startswith("II") or tok.startswith("2"):
                        a2, a3 = "yes", "no"
                    else:
                        a2 = a3 = "no"
                elif re.search(r"\bsevere\b", s, I):
                    a2 = a3 = "yes"
                else:
                    a2 = "yes"
                span_end = gr.end() if gr and gr.end() > am2.end() else am2.end()
                span_start = min(am2.start(), gr.start()) if gr else am2.start()
                if a2 is not None:
                    setf("acute_GvHD_II_III_IV", a2, s0 + span_start, s0 + span_end, "gvhd", neg, label="Acute GvHD II-IV")
                if a3 is not None:
                    fields.setdefault("acute_GvHD_III_IV", a3)
                if a3 == "yes":
                    dy = DAY.search(s)
                    if dy:
                        fields.setdefault("time_to_acute_GvHD_III_IV", float(dy.group(1)))
                elif a3 == "no":
                    fields.setdefault("time_to_acute_GvHD_III_IV", SENTINEL)

            # ---- chronic GvHD
            cg = CGVHD.search(s)
            if cg and "extensive_chronic_GvHD" not in fields:
                if PENDING.search(s):
                    ent("extensive_chronic_GvHD", None, s0 + cg.start(), s0 + cg.end(), "gvhd", label="Chronic GvHD (pending)")
                else:
                    ctx = s[max(0, cg.start() - 15):cg.end()]
                    neg = is_negated(s, cg.start(), cg.end())
                    if neg or re.search(r"\blimited\b", s, I):
                        v = "no"
                    elif re.search(r"\bextensive\b", ctx, I):
                        v = "yes"
                    else:
                        v = None
                    if v is not None:
                        setf("extensive_chronic_GvHD", v, s0 + cg.start(), s0 + cg.end(), "gvhd", neg, label="Extensive chronic GvHD")

            # ---- relapse (excluding "transplant after relapse" statements)
            if not tx:
                rm2 = RELAPSE.search(s)
                if rm2:
                    neg = is_negated(s, rm2.start(), rm2.end())
                    setf("relapse", "no" if neg else "yes", s0 + rm2.start(), s0 + rm2.end(), "relapse", neg, label="Relapse")
                elif REMISSION.search(s):
                    rs = REMISSION.search(s)
                    setf("relapse", "no", s0 + rs.start(), s0 + rs.end(), "relapse", label="Remission")

            # ---- free-text rejection / complication mentions
            for label, cat, rx in MENTIONS:
                for mt in rx.finditer(s):
                    ent(None, None, s0 + mt.start(), s0 + mt.end(), cat, is_negated(s, mt.start(), mt.end()), label=label)

        record = normalise_record(fields)
        found = {k: v for k, v in record.items() if v is not None}
        entities.sort(key=lambda e: e["start"])
        return dict(fields=found, entities=entities, n_fields=len(found))
