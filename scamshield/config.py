"""Settings and wiring."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict

from .engine import Engine
from .knowledge import DEFAULT_KB, HybridRetriever, load_patterns
from .llm import LLMClient


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    telegram_bot_token: str = ""
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    llm_api_key: str = ""
    llm_model: str = "gemini-2.5-flash"
    llm_vision_model: str = ""
    embed_model: str = ""  # e.g. gemini-embedding-001; empty = BM25 only
    patterns_file: str = str(DEFAULT_KB)

    def build_llm(self) -> LLMClient | None:
        local = "localhost" in self.llm_base_url or "127.0.0.1" in self.llm_base_url
        if not self.llm_api_key and not local:
            return None
        return LLMClient(base_url=self.llm_base_url, model=self.llm_model, api_key=self.llm_api_key,
                         vision_model=self.llm_vision_model or None, embed_model=self.embed_model or None)

    def build_engine(self) -> tuple[Engine, LLMClient | None]:
        llm = self.build_llm()
        embed = llm.embed if (llm and llm.embed_model) else None
        retriever = HybridRetriever(load_patterns(self.patterns_file), embed=embed)
        return Engine(retriever, judge=llm), llm
