"""Lokaler Webagent mit FastMCP und LangGraph."""

__version__ = "2.2.0"

from .agent import ask, ask_sync

__all__ = ["ask", "ask_sync"]
