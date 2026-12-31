"""Telegram bot:  python -m scamshield.bot

Forward a message or send a screenshot; get a verdict in English and Hindi.
Messages are processed in memory and never stored.
"""

from __future__ import annotations

import asyncio
import logging

from telegram import Update
from telegram.constants import ChatAction, ParseMode
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from .config import Settings
from .engine import Engine
from .llm import LLMClient, LLMError
from .messages import WELCOME, format_verdict

log = logging.getLogger("scamshield.bot")


class ScamShieldBot:
    def __init__(self, engine: Engine, llm: LLMClient | None) -> None:
        self.engine = engine
        self.llm = llm

    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await update.message.reply_text(WELCOME, parse_mode=ParseMode.HTML)

    async def on_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        text = (update.message.text or update.message.caption or "").strip()
        if not text:
            return
        await update.message.chat.send_action(ChatAction.TYPING)
        verdict = await asyncio.to_thread(self.engine.check, text[:5000])
        log.info("verdict=%s type=%s method=%s", verdict.label, verdict.scam_type, verdict.method)  # no content
        await update.message.reply_text(format_verdict(verdict), parse_mode=ParseMode.HTML,
                                        disable_web_page_preview=True)

    async def on_photo(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if self.llm is None:
            await update.message.reply_text("Screenshots need an AI key on the server. Please paste the text instead.\n"
                                            "कृपया स्क्रीनशॉट की जगह मैसेज का टेक्स्ट भेजें।")
            return
        await update.message.chat.send_action(ChatAction.TYPING)
        photo = update.message.photo[-1]  # largest size
        data = bytes(await (await photo.get_file()).download_as_bytearray())
        try:
            text = await asyncio.to_thread(self.llm.transcribe, data, "image/jpeg")
        except LLMError as exc:
            log.warning("could not read a picture: %s", exc)
            text = ""
        if update.message.caption:
            text = f"{update.message.caption}\n{text}"
        if not text.strip():
            await update.message.reply_text("I couldn't read any text in that image. · इस फोटो में कोई टेक्स्ट नहीं मिला।")
            return
        verdict = await asyncio.to_thread(self.engine.check, text[:5000])
        log.info("photo verdict=%s type=%s", verdict.label, verdict.scam_type)
        await update.message.reply_text(format_verdict(verdict), parse_mode=ParseMode.HTML,
                                        disable_web_page_preview=True)

    def build(self, token: str) -> Application:
        app = Application.builder().token(token).build()
        app.add_handler(CommandHandler(["start", "help"], self.start))
        app.add_handler(MessageHandler(filters.PHOTO, self.on_photo))
        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.on_text))
        return app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # httpx logs URLs that contain the bot token
    settings = Settings()
    if not settings.telegram_bot_token:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN in .env (get one from @BotFather on Telegram).")
    engine, llm = settings.build_engine()
    log.info("Starting ScamShield bot (LLM: %s)", llm.model if llm else "off, rules only")
    ScamShieldBot(engine, llm).build(settings.telegram_bot_token).run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
