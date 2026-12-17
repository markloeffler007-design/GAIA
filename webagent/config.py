"""Shared runtime defaults for local inference."""
import os


def model_name(role="MODEL"):
    if role == "VISION_MODEL":
        return os.getenv(role, "qwen2.5vl:3b")
    if role == "EMBED_MODEL":
        return os.getenv(role, "embeddinggemma")
    return os.getenv(role) or os.getenv("MODEL") or "qwen3:4b"
