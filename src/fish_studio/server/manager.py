"""Fish Speech synthesis via vLLM-Omni."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from fish_studio.runtime.vllm_health import check_vllm_http
from fish_studio.server.references import ReferenceClip
from fish_studio.server.settings import ServerSettings
from fish_studio.server.vllm_proxy import VllmFishProxy
from fish_studio.synthesis import SynthesisResult


class EngineManager:
    """Lazy-load the vLLM proxy and serialize first-load against concurrent requests."""

    def __init__(self, settings: ServerSettings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._loaded = False
        self._proxy = VllmFishProxy(settings.fish_speech)

    def ensure_loaded(self) -> VllmFishProxy:
        with self._lock:
            if not self._loaded:
                self._proxy.load()
                self._loaded = True
            return self._proxy

    def synthesize(
        self,
        *,
        text: str,
        language: str,
        references: list[ReferenceClip],
        match_timing: bool = True,
        source_text: str | None = None,
        source_language: str | None = None,
    ) -> SynthesisResult:
        proxy = self.ensure_loaded()
        return proxy.synthesize(
            text=text,
            language=language,
            references=references,
            match_timing=match_timing,
            source_text=source_text,
            source_language=source_language,
        )

    def info(self) -> dict[str, Any]:
        data = self._proxy.info()
        data["active"] = self._loaded
        data["attribution"] = "Built with Fish Audio"
        data["license"] = {
            "project": "MIT",
            "author": "Valerii Sydoruk",
            "fish_speech": "Fish Audio Research License",
        }
        return data

    def voice_similarity(self, take: Path, references: list[Path]) -> float | None:
        """Score a take against references without touching the engine."""
        return self._proxy.voice_similarity(take, references)

    def health(self) -> dict[str, Any]:
        try:
            vllm = check_vllm_http(self.settings.fish_speech.base_url)
        except Exception:
            return {"status": "unavailable"}
        return {"status": "ok" if vllm.get("ok") else "unavailable"}
