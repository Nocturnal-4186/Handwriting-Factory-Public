from pathlib import Path
from typing import Protocol

from . import Glyph


class Renderer(Protocol):
    def render(self, glyphs: list[Glyph], destination: Path) -> Path: ...
