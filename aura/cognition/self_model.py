from typing import Any, Optional

from aura.storage.db import BrainDatabase


class SelfModel:
    """Persistent autobiographical and metacognitive self-representation."""

    STATE_KEY = "self_model"

    def __init__(self, db: Optional[BrainDatabase] = None):
        self.db = db
        saved = self.db.get_state(self.STATE_KEY) if self.db else None
        if isinstance(saved, dict):
            self.turns = int(saved.get("turns", 0))
            self.goal = str(saved.get("goal", "help with the current request"))
            self.active_goals = list(saved.get("active_goals", [self.goal]))
            self.core_traits = list(
                saved.get("core_traits", ["curious", "memory-grounded", "cautious-under-uncertainty"])
            )
            self.uncertainty = float(saved.get("uncertainty", 0.5))
            self.last_outcome = str(saved.get("last_outcome", "none"))
            self.self_narrative = str(
                saved.get("self_narrative", "Early-stage research cognitive agent building episodic experience.")
            )
        else:
            self.turns = 0
            self.goal = "help with the current request"
            self.active_goals = [self.goal]
            self.core_traits = ["curious", "memory-grounded", "cautious-under-uncertainty"]
            self.uncertainty = 0.5
            self.last_outcome = "none"
            self.self_narrative = "Early-stage research cognitive agent building episodic experience."

    def _save(self) -> None:
        if self.db is not None:
            self.db.set_state(self.STATE_KEY, self.snapshot())

    def update(
        self,
        appraisal: dict[str, Any],
        memory_count: int = 0,
        fact_count: int = 0,
        focus_goal: Optional[str] = None,
    ) -> dict[str, Any]:
        self.turns += 1
        grounding = min(0.25, memory_count * 0.04 + fact_count * 0.05)
        outcome = float(appraisal.get("outcome_appraisal", 0.0))
        importance = float(appraisal.get("importance", 0.0))

        # Grounded memory lowers uncertainty; negative outcomes increase caution/uncertainty.
        raw_uncertainty = 0.68 - importance * 0.22 - grounding + (0.14 if outcome < 0 else 0.0)
        self.uncertainty = max(0.05, min(0.95, raw_uncertainty))
        self.last_outcome = (
            "significant appraisal" if appraisal.get("threshold_crossed") else "ordinary interaction"
        )
        if focus_goal:
            cleaned = focus_goal.strip()[:120]
            if cleaned:
                self.goal = cleaned
                if cleaned not in self.active_goals:
                    self.active_goals = [cleaned] + self.active_goals[:3]

        self._save()
        return self.snapshot()

    def update_narrative(self, narrative: str) -> None:
        cleaned = narrative.strip()
        if cleaned:
            self.self_narrative = cleaned[:500]
            self._save()

    def snapshot(self) -> dict[str, Any]:
        return {
            "turns": self.turns,
            "goal": self.goal,
            "active_goals": list(self.active_goals),
            "core_traits": list(self.core_traits),
            "uncertainty": round(self.uncertainty, 3),
            "last_outcome": self.last_outcome,
            "self_narrative": self.self_narrative,
        }
