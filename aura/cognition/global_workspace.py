from collections import deque
from typing import Any, Optional


class GlobalWorkspace:
    """Capacity-limited conscious broadcast integrating winning thalamic and cognitive signals."""

    def __init__(self, trace_limit: int = 3):
        self.recent_broadcasts: deque[dict[str, Any]] = deque(maxlen=trace_limit)

    def broadcast(
        self,
        user_text: str,
        memories: Any,
        appraisal: dict[str, Any],
        background: dict[str, Any],
        self_model: dict[str, Any],
        modulation: Optional[dict[str, Any]] = None,
        drives: Optional[dict[str, float]] = None,
        policy: Optional[dict[str, Any]] = None,
        feelings: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        # Accept either a gated Thalamic packet or a raw memory list for compatibility.
        if isinstance(memories, dict) and "admitted" in memories:
            gated_items = memories["admitted"]
            suppressed = memories.get("suppressed_count", 0)
        else:
            gated_items = list(memories)[:3] if memories else []
            suppressed = 0

        feelings_summary = {}
        if feelings:
            feelings_summary = {
                "primary": feelings.get("primary"),
                "secondary": feelings.get("secondary"),
                "mixed": feelings.get("mixed", False),
                "active": [
                    {"name": item["name"], "intensity": item["intensity"]}
                    for item in feelings.get("active_feelings", [])[:5]
                ],
                "categories": feelings.get("active_categories", []),
            }

        packet = {
            "input": user_text,
            "conscious_contents": gated_items,
            "suppressed_candidates": suppressed,
            "appraisal": appraisal,
            "feelings": feelings_summary,
            "neuromodulation": modulation or {},
            "drives": drives or {},
            "background": background,
            "self_model": self_model,
            "policy": (policy or {}).get("policy", "direct_answer"),
            "recent_focus": list(self.recent_broadcasts)[-2:],
        }
        self.recent_broadcasts.append(
            {
                "input_preview": user_text[:80],
                "policy": packet["policy"],
                "importance": appraisal.get("importance", 0.0),
                "admitted_count": len(gated_items),
            }
        )
        return packet
