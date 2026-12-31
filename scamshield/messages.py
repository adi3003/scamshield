"""Turn a Verdict into a chat reply (Telegram HTML)."""

from __future__ import annotations

from html import escape

from .engine import Verdict

HEADER = {
    "scam": ("🚨", "SCAM", "धोखा"),
    "suspicious": ("⚠️", "SUSPICIOUS", "संदिग्ध"),
    "safe": ("✅", "LOOKS SAFE", "सुरक्षित लगता है"),
}

WELCOME = (
    "🛡️ <b>ScamShield</b>\n\n"
    "Forward me any suspicious SMS or WhatsApp message, or send a screenshot. "
    "I'll tell you if it looks like a scam and what to do.\n\n"
    "कोई भी संदिग्ध SMS या WhatsApp मैसेज मुझे फॉरवर्ड करें या उसका स्क्रीनशॉट भेजें। "
    "मैं बताऊँगा कि यह धोखा है या नहीं और आपको क्या करना चाहिए।\n\n"
    "<i>I don't store your messages.</i>"
)


def format_verdict(v: Verdict) -> str:
    icon, en, hi = HEADER[v.label]
    lines = [f"{icon} <b>{en}</b> · {hi}"]
    if v.scam_title_en:
        lines.append(f"<b>{escape(v.scam_title_en)}</b>")
        if v.scam_title_hi:
            lines.append(escape(v.scam_title_hi))
    lines.append(f"Confidence: {round(v.confidence * 100)}%")
    if v.red_flags:
        lines.append("\n<b>Red flags:</b>")
        for f in v.red_flags[:5]:
            lines.append(f"• “{escape(f.quote[:120])}”: {escape(f.reason_en)}")
    if v.explanation_en:
        lines.append(f"\n{escape(v.explanation_en)}")
    if v.explanation_hi:
        lines.append(f"🗣️ {escape(v.explanation_hi)}")
    lines.append("\n<b>What to do · क्या करें:</b>")
    for a in v.advice_en:
        lines.append(f"• {escape(a)}")
    for a in v.advice_hi:
        lines.append(f"• {escape(a)}")
    if v.sources:
        links = " · ".join(f'<a href="{escape(s.url)}">{escape(s.title)}</a>' for s in v.sources)
        lines.append(f"\n📚 {links}")
    if v.note:
        lines.append(f"\n<i>{escape(v.note)}</i>")
    return "\n".join(lines)
