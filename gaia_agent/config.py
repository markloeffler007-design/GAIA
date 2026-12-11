import math
import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Config:
    endpoint: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini-2024-07-18"
    ollama_think: bool | None = None
    ollama_repeat_penalty: float = 1.1
    trace_ollama_thinking: bool = False
    token_parameter: str = "max_completion_tokens"
    key_env: str = "OPENAI_API_KEY"
    max_steps: int = 12
    seconds: float = 120.0
    output_tokens: int = 650
    total_tokens: int = 160000
    search_provider: str = "wikipedia"
    wikipedia_language: str = "en"
    searxng_url: str = "http://127.0.0.1:8080"
    search_key_env: str = "BRAVE_API_KEY"
    source_domains: tuple = ("wikipedia.org", "wikimedia.org", "nasa.gov", "loc.gov", "noaa.gov",
                             "britannica.com", "olympics.com", "eurostat.ec.europa.eu", "who.int")
    vision_dir: str = ""
    whisper_dir: str = ""
    ocr_language: str = "eng"
    max_attachment_mb: int = 32
    model_api: str | None = None

    def __post_init__(self):
        for k in ("max_steps", "output_tokens", "total_tokens", "max_attachment_mb"):
            x = getattr(self, k)
            if type(x) is not int or x < 1:
                raise ValueError(f"{k} muss eine positive ganze Zahl sein")
        if not math.isfinite(self.seconds) or self.seconds < 0:
            raise ValueError("seconds: ungültiger Grenzwert")
        u = urlsplit(self.endpoint)
        local = u.hostname in {"127.0.0.1", "localhost", "::1"}
        if (not (u.scheme == "https" or (u.scheme == "http" and local))
                or not u.hostname or u.username or u.password or u.query or u.fragment):
            raise ValueError("Modellendpunkt braucht HTTPS oder lokales HTTP ohne Zugangsdaten, Query oder Fragment")
        _ = u.port
        if self.model_api not in (None, "openai", "ollama"):
            raise ValueError("model_api muss openai oder ollama sein")
        if self.ollama_think is not None and type(self.ollama_think) is not bool:
            raise ValueError("ollama_think muss true oder false sein")
        if not math.isfinite(self.ollama_repeat_penalty) or self.ollama_repeat_penalty <= 0:
            raise ValueError("ollama_repeat_penalty muss positiv sein")
        if type(self.trace_ollama_thinking) is not bool:
            raise ValueError("trace_ollama_thinking muss true oder false sein")
        if self.trace_ollama_thinking and (self.api != "ollama" or not local):
            raise ValueError("trace_ollama_thinking erfordert einen lokalen Ollama-Endpunkt")
        if self.token_parameter not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("Unbekannter Ausgabetokenparameter")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("Modellname fehlt")
        for field in ("key_env", "search_key_env"):
            if not isinstance(getattr(self, field), str):
                raise ValueError(f"{field} muss der Name einer Umgebungsvariable oder leer sein")
        if not isinstance(self.source_domains, (tuple, list)) or not all(
                isinstance(s, str) and "." in s for s in self.source_domains):
            raise ValueError("source_domains muss eine Liste von Domains sein")

        if self.search_provider not in {"wikipedia", "searxng", "brave", "none"}:
            raise ValueError("search_provider muss wikipedia, searxng, brave oder none sein")
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", self.wikipedia_language):
            raise ValueError("Ungültige Wikipedia-Sprache")
        if self.search_provider == "searxng":
            url = urlsplit(self.searxng_url)
            local = url.hostname in {"127.0.0.1", "localhost", "::1"}
            if not (url.scheme == "https" or (url.scheme == "http" and local)) or (
                    not url.hostname or url.username or url.password or url.query or url.fragment):
                raise ValueError("searxng_url braucht HTTPS oder lokales HTTP ohne Zugangsdaten")
            _ = url.port

    @property
    def api(self):
        # A previously configured thinking flag selected native Ollama.
        return self.model_api or ("ollama" if self.ollama_think is not None else "openai")

    @property
    def chat_url(self):
        endpoint = urlsplit(self.endpoint)
        path = endpoint.path.rstrip("/")
        if self.api == "ollama":
            path = path.removesuffix("/api/chat").removesuffix("/v1").removesuffix("/api") + "/api/chat"
        else:
            path = path.removesuffix("/chat/completions") + "/chat/completions"
        return endpoint._replace(path=path).geturl()

    @property
    def wikipedia_host(self):
        return self.wikipedia_language + ".wikipedia.org"

    def search_unavailable_reason(self):
        if self.search_provider == "none":
            return 'Websuche ist deaktiviert (search_provider = "none")'
        if not self.source_domains:
            return "source_domains enthält keine freigegebenen Quelldomains"
        if self.search_provider == "wikipedia":
            if not any(self.wikipedia_host == d or self.wikipedia_host.endswith("." + d)
                       for d in self.source_domains):
                return f"{self.wikipedia_host} fehlt in source_domains"
        if self.search_provider == "brave" and not os.getenv(self.search_key_env):
            return (f"Brave-Schlüssel fehlt: Umgebungsvariable {self.search_key_env}"
                    if self.search_key_env else "Brave-Schlüssel fehlt: search_key_env konfigurieren")
        return ""

    def search_configured(self):
        return not self.search_unavailable_reason()

    def model_ready(self):
        return not self.key_env or bool(os.getenv(self.key_env))


def load_config(path):
    if path is None:
        return Config()
    with Path(path).open("rb") as f:
        settings = tomllib.load(f)
    # Accept TOML files written before the removal of monetary estimates.
    for legacy_key in ("max_usd", "input_usd_per_million", "output_usd_per_million"):
        settings.pop(legacy_key, None)
    return Config(**settings)
