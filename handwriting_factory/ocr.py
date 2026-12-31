from pathlib import Path
from typing import Protocol
from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    text: str
    box: tuple[int, int, int, int]  # left, top, right, bottom in pixels
    confidence: float


class Recognizer(Protocol):
    def recognize(self, page: Path) -> list[Detection]: ...
