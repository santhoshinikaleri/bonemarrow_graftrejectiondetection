"""Optional generative LLM layer (Claude via the official Anthropic SDK).

Used for (1) structured extraction from heavily free-form clinical notes, (2) clinician-facing
narrative explanations of a prediction and (3) case-level Q&A. Enabled when ANTHROPIC_API_KEY
(or ANTHROPIC_AUTH_TOKEN) is set, or when GRAFTGUARD_LLM_ENABLED=1 for `ant auth login` profiles.
Everything in the app works without it (rule-based NLP + template explanations).
"""
from __future__ import annotations

import json
import logging
import os

from config import LLM_MODEL
from .schema import FEATURES

try:
    import anthropic
except ImportError:  # pragma: no cover
    anthropic = None

log = logging.getLogger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"
SAFETY_NOTE = ("GraftGuard is a clinical decision-support research prototype. It never replaces clinical judgement; "
               "do not give definitive diagnoses or prescribe treatment.")


class LLMError(RuntimeError):
    pass


def _extraction_schema() -> dict:
    props = {}
    for f in FEATURES:
        if f.get("leaky") or f.get("derived"):
            continue
        if f["type"] == "cat":
            props[f["name"]] = {"anyOf": [{"type": "string", "enum": f["options"]}, {"type": "null"}],
                                "description": f["label"]}
        elif f["type"] == "day":
            props[f["name"]] = {"anyOf": [{"type": "number"}, {"type": "string", "enum": ["never"]}, {"type": "null"}],
                                "description": f"{f['label']} (post-transplant day number, 'never' if not achieved)"}
        else:
            props[f["name"]] = {"anyOf": [{"type": "number"}, {"type": "null"}], "description": f"{f['label']} ({f['unit']})"}
    fields = {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    evidence = {"type": "array", "items": {"type": "object", "properties": {"field": {"type": "string"}, "quote": {"type": "string"}},
                                           "required": ["field", "quote"], "additionalProperties": False}}
    return {"type": "object", "properties": {"fields": fields, "evidence": evidence},
            "required": ["fields", "evidence"], "additionalProperties": False}


class ClinicalLLM:
    def __init__(self, model: str = LLM_MODEL):
        self.model = model
        self._client = None

    @property
    def enabled(self) -> bool:
        if anthropic is None:
            return False
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                    or os.environ.get("GRAFTGUARD_LLM_ENABLED") == "1")

    def status(self) -> dict:
        return dict(enabled=self.enabled, model=self.model if self.enabled else None,
                    sdk_installed=anthropic is not None)

    def _get_client(self):
        if self._client is None:
            self._client = anthropic.Anthropic(timeout=120.0, max_retries=2)
        return self._client

    def _call(self, system: str, user: str, max_tokens: int, effort: str, schema: dict | None = None) -> str:
        if not self.enabled:
            raise LLMError("The clinical LLM assistant is not configured.")
        output_config = {"effort": effort}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        try:
            resp = self._get_client().beta.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config=output_config,
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        except anthropic.AuthenticationError as exc:
            raise LLMError("Anthropic authentication failed - check ANTHROPIC_API_KEY.") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("Anthropic rate limit reached - please retry shortly.") from exc
        except anthropic.BadRequestError as exc:
            raise LLMError(f"LLM request rejected: {exc.message}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"LLM service error ({exc.status_code}).") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not reach the Anthropic API (network error).") from exc
        if resp.stop_reason == "refusal":
            raise LLMError("The language model declined this request.")
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        if resp.stop_reason == "max_tokens" and schema is not None:
            raise LLMError("LLM output was truncated.")
        return text

    # ------------------------------------------------------------------ features
    def extract(self, note: str) -> dict:
        system = ("You extract structured variables from paediatric bone-marrow / haematopoietic stem cell transplant "
                  "clinical notes. Return null for anything not explicitly documented; never guess. Day values are "
                  "post-transplant day numbers. Use 'never' for engraftment that has not been achieved. "
                  "For each extracted field add a short verbatim quote from the note as evidence.")
        text = self._call(system, f"<clinical_note>\n{note}\n</clinical_note>", max_tokens=4000, effort="low",
                          schema=_extraction_schema())
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMError("LLM returned invalid JSON.") from exc
        fields = {k: v for k, v in data.get("fields", {}).items() if v is not None}
        return dict(fields=fields, evidence=data.get("evidence", []))

    def summarize(self, context: dict) -> str:
        system = ("You are a clinical decision-support assistant for a bone-marrow transplant team. Write a concise, "
                  "clinician-facing explanation of a machine-learning graft-outcome risk assessment. Use short sections "
                  "with these headings: Risk summary, Main contributing factors, Evidence in the note, Monitoring "
                  "considerations, Limitations. Ground every statement in the supplied data (model probability, Shapley "
                  "contributions, clinical indicators, extracted note evidence). " + SAFETY_NOTE)
        payload = json.dumps(context, indent=1, default=str)
        return self._call(system, f"<assessment>\n{payload}\n</assessment>", max_tokens=6000, effort="medium")

    def ask(self, question: str, context: dict) -> str:
        system = ("You answer questions from transplant clinicians about one patient's GraftGuard risk assessment. Use only "
                  "the supplied assessment data and general HSCT knowledge; say clearly when the data does not contain the "
                  "answer. Keep answers brief. " + SAFETY_NOTE)
        payload = json.dumps(context, indent=1, default=str)
        return self._call(system, f"<assessment>\n{payload}\n</assessment>\n\nQuestion: {question}",
                          max_tokens=4000, effort="medium")


def local_summary(result: dict) -> str:
    """Deterministic explanation used when no LLM is configured."""
    p = result["probability"]
    lines = ["Risk summary",
             f"- {result['label']} ({p * 100:.1f}% predicted probability of adverse transplant outcome) "
             f"from {result['model']['name']}."]
    unc = result.get("uncertainty") or {}
    if unc.get("consensus_std") is not None:
        lines.append(f"- Model consensus {unc['consensus_mean'] * 100:.1f}% +/- {unc['consensus_std'] * 100:.1f}% "
                     f"across {unc.get('n_models', 0)} models; agreement {unc.get('agreement', 0) * 100:.0f}%.")
    shap = (result.get("shap") or {}).get("contributions", [])
    up = [c for c in shap if c["phi"] > 0][:4]
    down = [c for c in shap if c["phi"] < 0][:3]
    lines.append("")
    lines.append("Main contributing factors")
    for c in up:
        lines.append(f"- {c['label']} = {c['display']} raised risk by {c['phi'] * 100:+.1f} pts")
    for c in down:
        lines.append(f"- {c['label']} = {c['display']} lowered risk by {c['phi'] * 100:+.1f} pts")
    ind = result.get("indicators") or []
    if ind:
        lines.append("")
        lines.append("Clinical indicators")
        for i in ind[:6]:
            lines.append(f"- [{i['severity'].upper()}] {i['title']}: {i['detail']}")
    ev = ((result.get("text_evidence") or {}).get("sentences") or [])[:3]
    if ev:
        lines.append("")
        lines.append("Evidence in the note")
        for s in ev:
            direction = "supports higher risk" if s["score"] > 0 else "supports lower risk"
            lines.append(f"- \"{s['text']}\" ({direction})")
    lines.append("")
    lines.append("Limitations")
    lines.append("- Trained on 187 paediatric transplants (UCI BMT dataset); notes in training were generated from structured "
                 "records. Decision support only - confirm with chimerism, marrow studies and clinical review.")
    return "\n".join(lines)
