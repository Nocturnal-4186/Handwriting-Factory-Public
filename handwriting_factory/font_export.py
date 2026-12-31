from pathlib import Path
from typing import Protocol

from . import Glyph


class FontExporter(Protocol):
    def export(self, glyphs: list[Glyph], destination: Path) -> Path: ...
