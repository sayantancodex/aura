from dataclasses import asdict, dataclass
from typing import Any, Optional

from aura.storage.db import BrainDatabase


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


@dataclass
class DriveState:
    energy: float = 1.0
    curiosity: float = 0.45
    social_rapport: float = 0.50
    cognitive_load: float = 0.10


class Homeostasis:
    """Tracks homeostatic drives (energy, curiosity, rapport, cognitive load)."""

    STATE_KEY = "drives"

    def __init__(self, db: Optional[BrainDatabase] = None):
        self.db = db
        saved = self.db.get_state(self.STATE_KEY) if self.db else None
        if isinstance(saved, dict):
            self.state = DriveState(
                energy=float(saved.get("energy", 1.0)),
                curiosity=float(saved.get("curiosity", 0.45)),
                social_rapport=float(saved.get("social_rapport", 0.50)),
                cognitive_load=float(saved.get("cognitive_load", 0.10)),
            )
        else:
            self.state = DriveState()

    def _save(self) -> None:
        if self.db is not None:
            self.db.set_state(self.STATE_KEY, self.snapshot())

    def update(self, text: str, appraisal: dict[str, Any], memory_count: int) -> dict[str, Any]:
        """Update homeostatic drives in response to an interaction turn."""
        t = text.lower()
        word_count = len(t.split())
        outcome = float(appraisal.get("outcome_appraisal", 0.0))
        importance = float(appraisal.get("importance", 0.0))
        is_question = "?" in text or any(
            t.startswith(prefix) for prefix in ("why ", "how ", "what ", "can you", "could you")
        )

        # Longer prompts and uncertain/important turns consume energy and add load.
        effort = min(0.18, 0.02 + word_count * 0.0015 + importance * 0.08)
        self.state.energy = clamp(self.state.energy - effort * 0.5)
        self.state.cognitive_load = clamp(
            self.state.cognitive_load * 0.82 + effort + (0.08 if outcome < 0 else 0.0)
        )

        # Novel questions and sparse memory recall elevate curiosity.
        novelty_boost = 0.10 if is_question else 0.02
        if memory_count == 0:
            novelty_boost += 0.08
        self.state.curiosity = clamp(self.state.curiosity * 0.9 + novelty_boost)

        # Rapport strengthens on constructive turns and cools slightly on friction.
        rapport_delta = outcome * 0.12 if outcome != 0 else 0.01
        self.state.social_rapport = clamp(self.state.social_rapport + rapport_delta)

        self._save()
        return self.snapshot()

    def recover(self, minutes: float = 0.25) -> dict[str, Any]:
        """Gradually restore energy and clear cognitive load during idle ticks."""
        rate = min(0.5, max(0.01, minutes * 0.08))
        self.state.energy = clamp(self.state.energy + rate * 0.5)
        self.state.cognitive_load = clamp(self.state.cognitive_load * (1.0 - rate))
        self.state.curiosity = clamp(self.state.curiosity + (0.45 - self.state.curiosity) * 0.05)
        self._save()
        return self.snapshot()

    def rest(self) -> dict[str, Any]:
        """Full sleep recovery after memory consolidation."""
        self.state.energy = 1.0
        self.state.cognitive_load = 0.05
        self.state.curiosity = clamp(max(self.state.curiosity, 0.45))
        self._save()
        return self.snapshot()

    def snapshot(self) -> dict[str, float]:
        return {k: round(float(v), 4) for k, v in asdict(self.state).items()}
