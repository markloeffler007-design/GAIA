import math
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Config:
    endpoint: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini-2024-07-18"
    ollama_think: bool | None = None
    token_parameter: str = "max_completion_tokens"
    key_env: str = "OPENAI_API_KEY"
    max_steps: int = 12
    seconds: float = 120.0
    output_tokens: int = 650
    total_tokens: int = 160000
    max_usd: float = 0.10
    input_usd_per_million: float = 1.0
    output_usd_per_million: float = 4.0
    search_key_env: str = "BRAVE_API_KEY"
    source_domains: tuple = ("wikipedia.org", "wikimedia.org", "nasa.gov", "loc.gov", "noaa.gov",
                             "britannica.com", "olympics.com", "eurostat.ec.europa.eu", "who.int")
    vision_dir: str = ""
    whisper_dir: str = ""
    ocr_language: str = "eng"
    max_attachment_mb: int = 32

    def __post_init__(self):
        for k in ("max_steps", "output_tokens", "total_tokens", "max_attachment_mb"):
            x = getattr(self, k)
            if type(x) is not int or x < 1:
                raise ValueError(f"{k} muss eine positive ganze Zahl sein")
        for k in ("seconds", "max_usd", "input_usd_per_million", "output_usd_per_million"):
            x = getattr(self, k)
            if not math.isfinite(x) or x < 0 or (k == "seconds" and x == 0):
                raise ValueError(f"{k}: ungültiger Grenzwert")
        u = urlsplit(self.endpoint)
        if not (u.scheme == "https" or (u.scheme == "http" and u.hostname in
                {"127.0.0.1", "localhost", "::1"})) or u.username or u.password or not u.hostname:
            raise ValueError("Modellendpunkt braucht HTTPS oder lokales HTTP")
        if self.ollama_think is not None and type(self.ollama_think) is not bool:
            raise ValueError("ollama_think muss true oder false sein")
        if self.token_parameter not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("Unbekannter Ausgabetokenparameter")
        if not self.model.strip():
            raise ValueError("Modellname fehlt")
        if not isinstance(self.source_domains, (tuple, list)) or not all(
                isinstance(s, str) and "." in s for s in self.source_domains):
            raise ValueError("source_domains muss eine Liste von Domains sein")

    def model_ready(self):
        return not self.key_env or bool(os.getenv(self.key_env))


def load_config(path):
    if path is None:
        return Config()
    with Path(path).open("rb") as f:
        return Config(**tomllib.load(f))
