"""Rules + retrieval + LLM, combined safety-first.

The LLM is good at nuance and at clearing false alarms, but it can be wrong or be talked
into things by the message itself. So:
  * its quotes must really exist in the message (otherwise they are dropped),
  * its scam type must be one of the retrieved patterns,
  * it cannot fully clear a message the rules consider a clear scam,
  * it cannot call something a scam with no verifiable red flag if the rules found nothing.
"""

from __future__ import annotations

import logging
import re
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from .knowledge import HybridRetriever, Pattern, Retrieved
from .signals import SIGNAL_PATTERN, Hit, find_signals, label_for, risk_score

log = logging.getLogger(__name__)
Label = Literal["scam", "suspicious", "safe"]
_SEVERITY = {"safe": 0, "suspicious": 1, "scam": 2}

REPORT_ADVICE_EN = "Report it at cybercrime.gov.in or call 1930. Report the sender on Sanchar Saathi (Chakshu)."
REPORT_ADVICE_HI = "cybercrime.gov.in पर शिकायत करें या 1930 पर कॉल करें। भेजने वाले नंबर की शिकायत संचार साथी (चक्षु) पर करें।"


class RedFlag(BaseModel):
    quote: str
    reason_en: str
    reason_hi: str = ""
    source: Literal["rule", "llm"]


class Source(BaseModel):
    title: str
    url: str


class Verdict(BaseModel):
    label: Label
    scam_type: str | None = None
    scam_title_en: str | None = None
    scam_title_hi: str | None = None
    confidence: float = Field(ge=0, le=1)
    risk_score: int
    red_flags: list[RedFlag]
    explanation_en: str
    explanation_hi: str
    advice_en: list[str]
    advice_hi: list[str]
    sources: list[Source]
    method: Literal["rules", "rules+llm"]
    dropped_llm_flags: int = 0
    note: str | None = None


class Judge(Protocol):
    def judge(self, text: str, hits: list[Hit], candidates: list[Retrieved]) -> dict: ...


def _squash(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


class Engine:
    def __init__(self, retriever: HybridRetriever, judge: Judge | None = None) -> None:
        self.retriever = retriever
        self.judge = judge
        self._by_id = {p.id: p for p in retriever.patterns}

    def candidates(self, text: str, hits: list[Hit], k: int = 3) -> list[Retrieved]:
        found = self.retriever.search(text, k=k)
        ids = {c.pattern.id for c in found}
        for hit in sorted(hits, key=lambda h: -h.weight):
            pid = SIGNAL_PATTERN.get(hit.id)
            if pid and pid not in ids and pid in self._by_id:
                found.insert(0, Retrieved(self._by_id[pid], score=0.0, bm25=0.0))
                ids.add(pid)
        return found

    def rules_type(self, hits: list[Hit], candidates: list[Retrieved]) -> Pattern | None:
        for hit in sorted(hits, key=lambda h: -h.weight):
            pid = SIGNAL_PATTERN.get(hit.id)
            if pid in self._by_id:
                return self._by_id[pid]
        return candidates[0].pattern if candidates else None

    def check(self, text: str) -> Verdict:
        text = text.strip()
        hits = find_signals(text)
        score = risk_score(hits)
        rules_label: Label = label_for(score)  # type: ignore[assignment]
        cands = self.candidates(text, hits)
        rule_flags = [RedFlag(quote=h.quote, reason_en=h.reason_en, reason_hi=h.reason_hi, source="rule")
                      for h in hits if h.weight > 0]

        if self.judge is not None:
            try:
                return self._with_llm(text, hits, score, rules_label, cands, rule_flags)
            except Exception as exc:  # LLM down or nonsense: rules still protect the user
                log.warning("LLM judge failed, using rules only: %s", exc)
                return self._rules_only(score, rules_label, hits, cands, rule_flags,
                                        note="AI check unavailable, result based on rules only.")
        return self._rules_only(score, rules_label, hits, cands, rule_flags)

    def _rules_only(self, score: int, label: Label, hits: list[Hit], cands: list[Retrieved],
                    flags: list[RedFlag], note: str | None = None) -> Verdict:
        pattern = self.rules_type(hits, cands) if label != "safe" else None
        if label == "safe":
            en = "No common scam signs found."
            hi = "कोई आम धोखाधड़ी का संकेत नहीं मिला।"
        else:
            reasons_en = "; ".join(f.reason_en.lower() for f in flags[:3])
            reasons_hi = "; ".join(f.reason_hi for f in flags[:3])
            if pattern:
                en = f"This looks like: {pattern.title_en}. It {reasons_en}."
                hi = f"यह {pattern.title_hi} जैसा लगता है। {reasons_hi}।"
            else:
                en, hi = f"Warning signs: {reasons_en}.", f"चेतावनी: {reasons_hi}।"
        confidence = min(0.95, 0.5 + 0.06 * abs(score)) if label != "safe" else max(0.5, 0.8 - 0.1 * max(score, 0))
        return self._build(label, pattern, round(confidence, 2), score, flags, en, hi, "rules", note=note)

    def _with_llm(self, text: str, hits: list[Hit], score: int, rules_label: Label, cands: list[Retrieved],
                  rule_flags: list[RedFlag]) -> Verdict:
        raw = self.judge.judge(text, hits, cands)
        llm_label = raw.get("label") if raw.get("label") in _SEVERITY else "suspicious"
        try:
            confidence = min(1.0, max(0.0, float(raw.get("confidence", 0.5))))
        except (TypeError, ValueError):
            confidence = 0.5

        haystack = _squash(text)
        llm_flags, dropped = [], 0
        for flag in raw.get("red_flags") or []:
            quote = str((flag or {}).get("quote", "")).strip()
            if quote and _squash(quote) in haystack:
                llm_flags.append(RedFlag(quote=quote, reason_en=str(flag.get("reason", "")), source="llm"))
            else:
                dropped += 1

        cand_ids = {c.pattern.id for c in cands}
        pattern = self._by_id.get(raw.get("scam_type")) if raw.get("scam_type") in cand_ids else None

        label: Label = llm_label  # type: ignore[assignment]
        note = None
        if rules_label == "scam" and llm_label == "safe":
            label, note = "suspicious", "The AI thought this was safe, but strong warning signs were found."
        elif llm_label == "scam" and not llm_flags and rules_label == "safe":
            label, note = "suspicious", "The AI flagged this but could not point to specific words."
        elif rules_label == "suspicious" and llm_label == "safe" and confidence < 0.7:
            label = "suspicious"
        if label != "safe" and pattern is None:
            pattern = self.rules_type(hits, cands)

        flags = rule_flags + [f for f in llm_flags if _squash(f.quote) not in {_squash(r.quote) for r in rule_flags}]
        en = str(raw.get("explanation_en") or "").strip() or ("No common scam signs found." if label == "safe" else "")
        hi = str(raw.get("explanation_hi") or "").strip()
        return self._build(label, pattern if label != "safe" else None, round(confidence, 2), score,
                           flags if label != "safe" else [f for f in flags if f.source == "rule"],
                           en, hi, "rules+llm", dropped=dropped, note=note)

    def _build(self, label: Label, pattern: Pattern | None, confidence: float, score: int, flags: list[RedFlag],
               en: str, hi: str, method: str, dropped: int = 0, note: str | None = None) -> Verdict:
        if label == "safe":
            advice_en = ["Looks fine, but never share an OTP, PIN or CVV with anyone."]
            advice_hi = ["ठीक लगता है, फिर भी OTP, PIN या CVV किसी को न बताएं।"]
        else:
            advice_en = ["Do not click links, call numbers, install apps or pay anything from this message."]
            advice_hi = ["इस मैसेज के लिंक पर क्लिक न करें, नंबर पर कॉल न करें, कोई ऐप इंस्टॉल न करें और पैसे न भेजें।"]
            if pattern:
                advice_en.append(pattern.advice)
            advice_en.append(REPORT_ADVICE_EN)
            advice_hi.append(REPORT_ADVICE_HI)
        sources = [Source(title=pattern.title_en, url=pattern.source_url)] if pattern else []
        if label != "safe" and not any(s.url == "https://cybercrime.gov.in" for s in sources):
            sources.append(Source(title="National Cyber Crime Reporting Portal", url="https://cybercrime.gov.in"))
        return Verdict(label=label, scam_type=pattern.id if pattern else None,
                       scam_title_en=pattern.title_en if pattern else None,
                       scam_title_hi=pattern.title_hi if pattern else None, confidence=confidence, risk_score=score,
                       red_flags=flags, explanation_en=en, explanation_hi=hi, advice_en=advice_en,
                       advice_hi=advice_hi, sources=sources, method=method, dropped_llm_flags=dropped, note=note)
