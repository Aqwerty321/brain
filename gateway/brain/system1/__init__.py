"""Local System 1 decision engine subsystem for Brain & GraphKV."""
from __future__ import annotations

from .schema import (
    AGENT_DECISIONS,
    GRAPHKV_OPS,
    INTENT_CLASSES,
    System1Result,
    build_brain_decision_questions,
)

__all__ = [
    "AGENT_DECISIONS",
    "GRAPHKV_OPS",
    "INTENT_CLASSES",
    "System1DecisionEngine",
    "System1Result",
    "build_brain_decision_questions",
    "get_engine",
]


def __getattr__(name: str):
    if name in ("System1DecisionEngine", "get_engine"):
        from . import engine
        return getattr(engine, name)
    raise AttributeError(name)
