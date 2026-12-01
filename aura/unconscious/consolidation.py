import json
from typing import Any, Optional

from aura.cognition.self_model import SelfModel
from aura.memory.hippocampus import Hippocampus
from aura.memory.neocortex import Neocortex


class SleepConsolidator:
    """Distills unconsolidated episodic memories into durable neocortical schemas."""

    def __init__(
        self,
        hippocampus: Hippocampus,
        neocortex: Neocortex,
        self_model: SelfModel,
        feelings: Optional[Any] = None,
    ):
        self.hippocampus = hippocampus
        self.neocortex = neocortex
        self.self_model = self_model
        self.feelings = feelings

    def consolidate(self, llm: Any = None, max_episodes: int = 10) -> dict[str, Any]:
        episodes = self.hippocampus.unconsolidated(limit=max_episodes)
        if not episodes:
            return {"consolidated_episodes": 0, "facts_added": 0, "mode": "noop"}

        facts_added = 0
        mode = "heuristic"
        extracted: Optional[dict[str, Any]] = None

        if llm is not None:
            compact = [
                {
                    "id": ep["id"],
                    "user": ep["user_text"][:220],
                    "assistant": ep["assistant_text"][:220],
                    "importance": ep["importance"],
                    "valence": ep["valence"],
                }
                for ep in episodes
            ]
            extracted = llm.complete_json(
                system_prompt=(
                    "You are AURA's sleep consolidation module. Distill durable semantic facts, "
                    "user preferences, or behavioral lessons from recent episodes. "
                    "Return JSON with keys: facts (list of {category, subject, fact, confidence, source_id}) "
                    "and self_reflection (short 1-sentence identity/experience summary)."
                ),
                user_prompt=json.dumps(compact, ensure_ascii=False),
                temperature=0.1,
                timeout=30,
            )

        if isinstance(extracted, dict) and isinstance(extracted.get("facts"), list):
            mode = "llm"
            for item in extracted["facts"][:8]:
                if not isinstance(item, dict):
                    continue
                fact_text = str(item.get("fact", "")).strip()
                if not fact_text:
                    continue
                emb = llm.embed(fact_text) if llm is not None else None
                self.neocortex.upsert_fact(
                    category=str(item.get("category", "lesson")),
                    subject=str(item.get("subject", "general")),
                    fact=fact_text,
                    confidence=float(item.get("confidence", 0.7)),
                    source_episode_id=item.get("source_id"),
                    embedding=emb,
                )
                facts_added += 1
            reflection = str(extracted.get("self_reflection", "")).strip()
            if reflection:
                self.self_model.update_narrative(reflection)
        else:
            # Deterministic offline consolidation fallback.
            for ep in episodes:
                imp = float(ep.get("importance", 0.0))
                val = float(ep.get("valence", 0.0))
                if imp < 0.35 and abs(val) < 0.25:
                    continue
                category = "lesson" if val < -0.15 else "episodic_summary"
                fact_text = f"User asked: '{ep['user_text'][:110]}' -> Outcome valence {val:+.2f}"
                emb = llm.embed(fact_text) if llm is not None else None
                self.neocortex.upsert_fact(
                    category=category,
                    subject="interaction",
                    fact=fact_text,
                    confidence=min(0.85, 0.45 + imp * 0.4),
                    source_episode_id=ep["id"],
                    embedding=emb,
                )
                facts_added += 1

            self.self_model.update_narrative(
                f"Consolidated {len(episodes)} episodes across {self.self_model.turns} turns; "
                f"current focus: {self.self_model.goal}."
            )

        self.hippocampus.mark_consolidated([int(ep["id"]) for ep in episodes])
        neural_report = (
            self.feelings.consolidate_plasticity()
            if self.feelings is not None and hasattr(self.feelings, "consolidate_plasticity")
            else None
        )
        report: dict[str, Any] = {
            "consolidated_episodes": len(episodes),
            "facts_added": facts_added,
            "mode": mode,
        }
        if neural_report is not None:
            report["neural_training"] = neural_report
        return report

