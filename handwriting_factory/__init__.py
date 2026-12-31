"""Shared data contracts for local handwriting adapters."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Glyph:
    character: str
    image: Path
    source: str  # Original material ID or model version
