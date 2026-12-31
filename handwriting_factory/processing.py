from pathlib import Path
from typing import Protocol


class Preprocessor(Protocol):
    def prepare(self, source: Path, destination: Path) -> Path: ...


class PageProcessor(Protocol):
    version: str

    def process(self, data: bytes, destination: Path, max_pixels: int) -> dict: ...
