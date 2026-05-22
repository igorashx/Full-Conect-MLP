from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class History:
    history: dict[str, list[float]] = field(default_factory=dict)

    def append(self, values: dict[str, float]) -> None:
        for key, value in values.items():
            self.history.setdefault(key, []).append(float(value))

    @property
    def epochs(self) -> int:
        if not self.history:
            return 0
        first_key = next(iter(self.history))
        return len(self.history[first_key])

    def as_dict(self) -> dict[str, list[float]]:
        return {key: list(values) for key, values in self.history.items()}

    def __getitem__(self, item: str) -> list[float]:
        return self.history[item]
