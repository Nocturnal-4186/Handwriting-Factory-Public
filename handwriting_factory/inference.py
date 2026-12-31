from pathlib import Path
from typing import Protocol

from . import Glyph


class Generator(Protocol):
    def generate(self, character: str, references: list[Glyph], destination: Path) -> Glyph: ...
