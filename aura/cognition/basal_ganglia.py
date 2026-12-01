from typing import Any, Optional

from aura.storage.db import BrainDatabase

POLICIES: dict[str, str] = {
    "direct_answer": "Respond clearly and directly using grounded workspace context.",
    "deep_deliberate": "Reason carefully step by step, connect recalled memories, and surface nuances.",
    "clarify_first": "Identify ambiguities and ask focused clarifying questions before assuming.",
    "verify_and_correct": "Double-check claims against known facts, acknowledge gaps, and avoid overclaiming.",
    "exploratory_dialogue": "Engage curiosity, synthesize ideas, and suggest productive follow-up directions.",
}


class BasalGanglia:
    """Action-selection and TD(lambda) reward-prediction-error (RPE) policy learner."""

    STATE_KEY = "basal_ganglia"

    def __init__(
        self,
        db: Optional[BrainDatabase] = None,
        alpha: float = 0.2,
        trace_decay: float = 0.7,
    ):
        self.db = db
        self.alpha = alpha
        self.trace_decay = max(0.0, min(1.0, trace_decay))
        saved = self.db.get_state(self.STATE_KEY) if self.db else None
        if isinstance(saved, dict):
            self.q_values: dict[str, float] = {
                p: float(saved.get("q_values", {}).get(p, 0.5)) for p in POLICIES
            }
            self.eligibility: dict[str, float] = {
                p: float(saved.get("eligibility", {}).get(p, 0.0)) for p in POLICIES
            }
            self.last_policy: Optional[str] = saved.get("last_policy")
            self.last_rpe: float = float(saved.get("last_rpe", 0.0))
        else:
            self.q_values = {p: 0.5 for p in POLICIES}
            self.eligibility = {p: 0.0 for p in POLICIES}
            self.last_policy = None
            self.last_rpe = 0.0

    def _save(self) -> None:
        if self.db is not None:
            self.db.set_state(self.STATE_KEY, self.snapshot())

    def reset_traces(self) -> None:
        """Clear eligibility traces at episode or sleep boundaries."""
        self.eligibility = {p: 0.0 for p in POLICIES}
        self._save()

    def learn_from_outcome(self, appraisal: dict[str, Any]) -> float:
        """Update policy values along active eligibility traces via TD(lambda) RPE."""
        if not self.last_policy or self.last_policy not in self.q_values:
            return 0.0
        outcome = float(appraisal.get("outcome_appraisal", 0.0))
        if outcome == 0.0:
            return 0.0
        # Map [-1, 1] appraisal outcome into [0, 1] reward signal.
        reward = max(0.0, min(1.0, 0.5 + outcome * 0.5))
        old_q = self.q_values[self.last_policy]
        rpe = reward - old_q
        # Ensure current predecessor always receives full step weight even on legacy snapshots.
        active_traces = dict(self.eligibility)
        if active_traces.get(self.last_policy, 0.0) == 0.0:
            active_traces[self.last_policy] = 1.0
        for policy_name, trace in active_traces.items():
            if trace > 1e-4 and policy_name in self.q_values:
                updated = self.q_values[policy_name] + self.alpha * rpe * trace
                self.q_values[policy_name] = round(max(0.0, min(1.0, updated)), 4)
        self.last_rpe = round(rpe, 4)
        self._save()
        return self.last_rpe

    def select_policy(
        self,
        text: str,
        affect: dict[str, float],
        drives: dict[str, float],
        uncertainty: float,
    ) -> dict[str, Any]:
        """Score available response policies and pick the highest-utility action."""
        lowered = text.lower().strip()
        words = len(lowered.split())
        caution = float(affect.get("caution", 0.0))
        frustration = float(affect.get("frustration", 0.0))
        valence = float(affect.get("valence", 0.0))
        curiosity = float(drives.get("curiosity", 0.45))
        is_greeting = words <= 7 and any(
            g in lowered for g in ("hey", "hi", "hello", "how are you", "whats up", "what's up", "morning", "evening")
        ) and caution < 0.25

        scores = dict(self.q_values)
        if is_greeting:
            scores["direct_answer"] += 0.30
            scores["exploratory_dialogue"] += 0.25
            scores["clarify_first"] -= 0.30
        else:
            scores["direct_answer"] += 0.15 if words <= 18 and uncertainty < 0.6 else 0.0
            scores["deep_deliberate"] += 0.25 if words > 18 or float(affect.get("arousal", 0.0)) > 0.5 else 0.0
            scores["clarify_first"] += (uncertainty - 0.55) * 0.6 if words < 12 and uncertainty > 0.6 else 0.0

        scores["verify_and_correct"] += caution * 0.65 + frustration * 0.45
        scores["exploratory_dialogue"] += max(0.0, curiosity - 0.5) * 0.55 + max(0.0, valence) * 0.2

        chosen = max(scores, key=lambda name: scores[name])
        for policy_name in self.eligibility:
            self.eligibility[policy_name] = round(self.eligibility[policy_name] * self.trace_decay, 4)
        self.eligibility[chosen] = 1.0
        self.last_policy = chosen
        self._save()
        return {
            "policy": chosen,
            "guidance": POLICIES[chosen],
            "score": round(scores[chosen], 4),
            "last_rpe": self.last_rpe,
            "eligibility": {k: round(v, 4) for k, v in self.eligibility.items()},
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "q_values": {k: round(v, 4) for k, v in self.q_values.items()},
            "eligibility": {k: round(v, 4) for k, v in self.eligibility.items()},
            "last_policy": self.last_policy,
            "last_rpe": self.last_rpe,
        }

