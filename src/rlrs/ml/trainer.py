"""Trainer protocol definitions."""

from __future__ import annotations

from typing import Any, Protocol


class Trainer(Protocol):
    def train(self) -> dict[str, Any]: ...

    def eval(self) -> dict[str, Any]: ...

    def infer(self, inputs: Any) -> Any: ...
