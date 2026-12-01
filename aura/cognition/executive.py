import json
from typing import Any, Optional

from aura.config import ENABLE_INNER_MONOLOGUE


class Executive:
    """Prefrontal executive control: goal tracking, inner monologue, and inhibition critic."""

    def infer_goal(self, text: str, current_goal: str) -> Optional[str]:
        cleaned = " ".join(text.strip().split())
        if len(cleaned.split()) < 4:
            return None
        lowered = cleaned.lower()
        is_feedback = any(w in lowered for w in ("thanks", "thank you", "awesome", "worked", "great"))
        request_cues = (
            "want to",
            "help me",
            "need to",
            "let's",
            "can you",
            "could you",
            "build ",
            "implement ",
            "design ",
            "fix the",
            "explain ",
            "create ",
        )
        if not is_feedback and any(cue in lowered for cue in request_cues):
            return cleaned[:100]
        return current_goal

    def should_deliberate(
        self,
        modulation: dict[str, Any],
        policy: dict[str, Any],
        uncertainty: float,
    ) -> bool:
        if not ENABLE_INNER_MONOLOGUE:
            return False
        return bool(
            modulation.get("require_critic")
            or policy.get("policy") in ("deep_deliberate", "verify_and_correct", "clarify_first")
        )

    def deliberate(
        self,
        workspace: dict[str, Any],
        modulation: dict[str, Any],
        policy: dict[str, Any],
        llm: Any = None,
    ) -> Optional[dict[str, Any]]:
        """Run a private prefrontal inner-monologue and inhibition check before speaking."""
        uncertainty = float(workspace.get("self_model", {}).get("uncertainty", 0.5))
        if not self.should_deliberate(modulation, policy, uncertainty):
            return None

        if llm is not None:
            system_prompt = (
                "You are AURA's Prefrontal Executive inner critic. "
                "Briefly plan the response and check for missing facts, assumptions, or overconfidence. "
                "Return JSON with keys: plan, risks_or_gaps, inhibition_check."
            )
            user_prompt = json.dumps(
                {
                    "input": workspace.get("input"),
                    "policy": policy.get("policy"),
                    "conscious_contents": workspace.get("conscious_contents", [])[:4],
                    "uncertainty": uncertainty,
                    "caution": workspace.get("appraisal", {}).get("affect", {}).get("caution", 0.0),
                },
                ensure_ascii=False,
            )
            critique = llm.complete_json(system_prompt, user_prompt, temperature=0.1, timeout=20)
            if isinstance(critique, dict) and critique:
                return {
                    "mode": "llm_critic",
                    "plan": str(critique.get("plan", policy.get("guidance", ""))),
                    "risks_or_gaps": str(critique.get("risks_or_gaps", "")),
                    "inhibition_check": str(critique.get("inhibition_check", "")),
                }

        # Deterministic prefrontal inhibition fallback when offline or fast-pathing.
        admitted_count = len(workspace.get("conscious_contents", []))
        return {
            "mode": "rule_critic",
            "plan": policy.get("guidance", ""),
            "risks_or_gaps": (
                "No grounded long-term memory matched; state assumptions clearly."
                if admitted_count == 0
                else f"Grounded on {admitted_count} workspace signals."
            ),
            "inhibition_check": "Do not overclaim certainty; align tone with active caution/energy.",
        }

