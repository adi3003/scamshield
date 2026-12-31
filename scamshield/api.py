"""REST API:  uvicorn scamshield.api:create_app --factory"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings
from .engine import Engine, Verdict
from .llm import LLMClient, LLMError

STATIC = Path(__file__).resolve().parents[1] / "static"


class CheckRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class ImageCheck(BaseModel):
    extracted_text: str
    verdict: Verdict


def create_app(engine: Engine | None = None, llm: LLMClient | None = None) -> FastAPI:
    if engine is None:
        engine, llm = Settings().build_engine()
    app = FastAPI(title="ScamShield", version=__version__,
                  description="Check Indian SMS/WhatsApp messages for scams")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "llm": engine.judge is not None, "patterns": len(engine.retriever.patterns)}

    @app.get("/patterns")
    def patterns() -> list[dict]:
        return [{"id": p.id, "title_en": p.title_en, "title_hi": p.title_hi, "source_url": p.source_url}
                for p in engine.retriever.patterns]

    @app.post("/check", response_model=Verdict)
    def check(req: CheckRequest) -> Verdict:
        return engine.check(req.text)

    @app.post("/check/image", response_model=ImageCheck)
    def check_image(file: Annotated[UploadFile, File()]) -> ImageCheck:
        if llm is None:
            raise HTTPException(503, "Screenshots need a language model that can see. Please paste the text.")
        data = file.file.read(8 * 1024 * 1024 + 1)
        if len(data) > 8 * 1024 * 1024:
            raise HTTPException(413, "The picture is larger than 8 MB.")
        if not (file.content_type or "").startswith("image/"):
            raise HTTPException(415, "Please choose a picture.")
        try:
            text = llm.transcribe(data, file.content_type)
        except LLMError as exc:
            raise HTTPException(502, "The language model could not read the picture. Please paste the text.") from exc
        if not text:
            raise HTTPException(422, "There is no text in this picture.")
        return ImageCheck(extracted_text=text, verdict=engine.check(text[:5000]))

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    return app
