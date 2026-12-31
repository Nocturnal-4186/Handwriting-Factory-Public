from typing import Protocol

from . import Glyph


class GlyphStore(Protocol):
    def find(self, character: str) -> list[Glyph]: ...

    def add(self, glyph: Glyph) -> None: ...
