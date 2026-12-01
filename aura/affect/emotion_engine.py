from dataclasses import asdict, dataclass
import re
from typing import Any, Optional

from aura.affect.drives import DriveState, clamp as _clamp
from aura.config import EMOTION_DECAY, ENABLE_LLM_APPRAISAL, IMPORTANCE_THRESHOLD
from aura.storage.db import BrainDatabase

POSITIVE_CUES = {
    "thanks",
    "thank",
    "great",
    "good",
    "worked",
    "helpful",
    "excellent",
    "awesome",
    "love",
    "nice",
    "perfect",
    "clear",
    "appreciate",
    "trust",
    "smart",
    "brilliant",
    "amazing",
    "best",
    "happy",
    "glad",
}
NEGATIVE_CUES = {
    "wrong",
    "bad",
    "failed",
    "fail",
    "error",
    "broken",
    "unhelpful",
    "incorrect",
    "bug",
    "crash",
    "crashed",
    "stuck",
    "confused",
    "issue",
    "hate",
    "dislike",
    "worst",
    "useless",
    "terrible",
    "awful",
    "stupid",
    "dumb",
    "trash",
    "garbage",
    "suck",
    "sucks",
    "annoying",
    "angry",
    "mad",
    "upset",
    "disappointed",
    "hurt",
    "pathetic",
    "horrible",
    "worthless",
}
NEGATION_WORDS = {
    "not",
    "never",
    "no",
    "dont",
    "don't",
    "cant",
    "can't",
    "wont",
    "won't",
    "isnt",
    "isn't",
    "arent",
    "aren't",
    "wasnt",
    "wasn't",
    "hardly",
    "nothing",
    "neither",
}
INTENSIFIERS = {"actually", "really", "very", "extremely", "totally", "completely", "so"}
CURIOSITY_CUES = ("why", "how", "what if", "imagine", "explore", "explain", "design", "brain")


def count_affect_cues(text: str) -> tuple[int, int]:
    """Count negation-aware positive and negative cues in text."""
    tokens = re.findall(r"[a-z']+", text.lower())
    pos = 0
    neg = 0
    for i, tok in enumerate(tokens):
        window = tokens[max(0, i - 4) : i]
        negated = any(w in NEGATION_WORDS for w in window)
        if tok in POSITIVE_CUES:
            if negated:
                neg += 1
            else:
                pos += 1
        elif tok in NEGATIVE_CUES:
            if negated:
                # Negated negative (e.g. "not bad") softens rather than boosting hostility.
                pos += 1
            else:
                neg += 1
    return pos, neg


@dataclass
class AffectState:
    valence: float = 0.0
    arousal: float = 0.1
    caution: float = 0.0
    familiarity: float = 0.0
    curiosity: float = 0.3
    frustration: float = 0.0


@dataclass
class Neuromodulation:
    """Neuromodulatory state translated into concrete runtime parameters."""

    dopamine: float
    cortisol: float
    norepinephrine: float
    serotonin: float
    temperature: float
    top_p: float
    max_tokens: int
    retrieval_limit: int
    require_critic: bool
    salience_threshold: float

    def to_dict(self) -> dict[str, Any]:
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in asdict(self).items()}


class EmotionEngine:
    """Functional limbic appraisal and neuromodulation engine (not subjective feelings)."""

    STATE_KEY = "affect"

    def __init__(self, db: Optional[BrainDatabase] = None):
        self.db = db
        saved = self.db.get_state(self.STATE_KEY) if self.db else None
        if isinstance(saved, dict):
            self.state = AffectState(
                valence=float(saved.get("valence", 0.0)),
                arousal=float(saved.get("arousal", 0.1)),
                caution=float(saved.get("caution", 0.0)),
                familiarity=float(saved.get("familiarity", 0.0)),
                curiosity=float(saved.get("curiosity", 0.3)),
                frustration=float(saved.get("frustration", 0.0)),
            )
        else:
            self.state = AffectState()

    def _save(self) -> None:
        if self.db is not None:
            self.db.set_state(self.STATE_KEY, self.snapshot())

    def _heuristic_appraise(self, text: str, memories: list[dict[str, Any]]) -> dict[str, float]:
        t = text.lower()
        tokens = re.findall(r"[a-z']+", t)
        pos, neg = count_affect_cues(text)
        curious = sum(1 for w in CURIOSITY_CUES if w in t) + (1 if "?" in text else 0)
        urgency = 0.25 if ("!" in text or "urgent" in t or "now" in t) else 0.0
        intensifier = 1.25 if any(w in INTENSIFIERS for w in tokens) else 1.0
        personal_hit = any(w in tokens for w in ("you", "your", "yourself")) and (pos or neg)
        personal_target = 1.25 if personal_hit else 1.0

        outcome = _clamp((pos - neg) * 0.42 * intensifier * personal_target, -1.0, 1.0)
        novelty = _clamp(0.25 + curious * 0.15 - min(0.25, len(memories) * 0.05), 0.0, 1.0)
        memory_factor = min(1.0, 0.45 + 0.12 * len(memories))
        significance = _clamp(
            abs(outcome) * max(0.55, memory_factor)
            + urgency * 0.35
            + (0.22 if personal_hit else 0.0)
            + (0.2 if curious >= 2 else 0.0),
            0.0,
            1.0,
        )
        return {
            "outcome": outcome,
            "significance": significance,
            "novelty": novelty,
            "pos_hits": float(pos),
            "neg_hits": float(neg),
        }

    def _llm_appraise(self, text: str, llm: Any) -> Optional[dict[str, float]]:
        result = llm.complete_json(
            system_prompt=(
                "Score the user's message on computational appraisal axes. "
                "Return JSON with keys: outcome (-1.0 to 1.0), significance (0.0 to 1.0), "
                "novelty (0.0 to 1.0)."
            ),
            user_prompt=text,
            temperature=0.05,
        )
        if not isinstance(result, dict):
            return None
        try:
            return {
                "outcome": _clamp(float(result.get("outcome", 0.0)), -1.0, 1.0),
                "significance": _clamp(float(result.get("significance", 0.3)), 0.0, 1.0),
                "novelty": _clamp(float(result.get("novelty", 0.4)), 0.0, 1.0),
            }
        except (TypeError, ValueError):
            return None

    def appraise(
        self,
        text: str,
        memories: list[dict[str, Any]],
        llm: Any = None,
    ) -> dict[str, Any]:
        """Appraise input + recalled context, update affect state, and return appraisal summary."""
        heur = self._heuristic_appraise(text, memories)
        if ENABLE_LLM_APPRAISAL and llm is not None and len(text.split()) >= 4:
            llm_scores = self._llm_appraise(text, llm)
            if llm_scores:
                heur["outcome"] = 0.4 * heur["outcome"] + 0.6 * llm_scores["outcome"]
                heur["significance"] = max(heur["significance"], llm_scores["significance"])
                heur["novelty"] = llm_scores["novelty"]

        outcome = heur["outcome"]
        significance = heur["significance"]
        novelty = heur["novelty"]

        # Decay toward neutral homeostatic baseline before applying new impulse.
        self.state.valence *= EMOTION_DECAY
        self.state.arousal = 0.1 + (self.state.arousal - 0.1) * EMOTION_DECAY
        self.state.caution *= EMOTION_DECAY
        self.state.familiarity *= EMOTION_DECAY
        self.state.curiosity = 0.25 + (self.state.curiosity - 0.25) * EMOTION_DECAY
        self.state.frustration *= EMOTION_DECAY

        crossed = significance >= IMPORTANCE_THRESHOLD
        # Proportional continuous mood shift on every emotional cue; amplified above threshold.
        gain = 0.95 if crossed else 0.60
        if outcome != 0.0:
            self.state.valence = _clamp(
                self.state.valence + outcome * max(0.35, significance) * gain, -1.0, 1.0
            )
            self.state.arousal = _clamp(
                self.state.arousal + significance * (0.65 if crossed else 0.35), 0.0, 1.0
            )

        if outcome < 0 or heur["neg_hits"] > 0:
            neg_mag = max(abs(outcome), min(1.0, heur["neg_hits"] * 0.28))
            self.state.caution = _clamp(self.state.caution + neg_mag * 0.42, 0.0, 1.0)
            self.state.frustration = _clamp(self.state.frustration + neg_mag * 0.35, 0.0, 1.0)
            self.state.familiarity = _clamp(self.state.familiarity * 0.85, 0.0, 1.0)
        elif outcome > 0 or heur["pos_hits"] > 0:
            self.state.familiarity = _clamp(
                self.state.familiarity + 0.12 + max(0.0, outcome) * 0.15, 0.0, 1.0
            )
            self.state.frustration = _clamp(self.state.frustration * 0.7, 0.0, 1.0)
            relief = 0.65 - min(0.25, max(0.0, outcome) * 0.25)
            self.state.caution = _clamp(self.state.caution * relief, 0.0, 1.0)

        if memories and outcome >= 0:
            self.state.familiarity = _clamp(
                self.state.familiarity + min(0.15, len(memories) * 0.03), 0.0, 1.0
            )

        self.state.curiosity = _clamp(self.state.curiosity + novelty * 0.25, 0.0, 1.0)
        self._save()

        return {
            "outcome_appraisal": round(outcome, 4),
            "importance": round(significance, 4),
            "novelty": round(novelty, 4),
            "threshold": IMPORTANCE_THRESHOLD,
            "threshold_crossed": crossed,
            "affect": self.snapshot(),
        }

    def decay_idle(self, rate: float = 0.94) -> dict[str, float]:
        """Relax affect gently toward baseline during DMN background ticks."""
        self.state.valence *= rate
        self.state.arousal = 0.1 + (self.state.arousal - 0.1) * rate
        self.state.caution *= rate
        self.state.frustration *= rate
        self._save()
        return self.snapshot()

    def modulate(self, drives: Optional[DriveState] = None) -> Neuromodulation:
        """Convert limbic affect and homeostatic drives into causal runtime parameters."""
        d = drives or DriveState()
        dopamine = _clamp(0.4 + max(0.0, self.state.valence) * 0.35 + self.state.curiosity * 0.35)
        cortisol = _clamp(self.state.caution * 0.55 + self.state.frustration * 0.35 + d.cognitive_load * 0.3)
        norepinephrine = _clamp(self.state.arousal * 0.65 + d.curiosity * 0.25 + cortisol * 0.2)
        serotonin = _clamp(0.5 + d.social_rapport * 0.3 - self.state.frustration * 0.35)

        temperature = _clamp(0.55 + dopamine * 0.28 - cortisol * 0.35, 0.15, 0.95)
        top_p = _clamp(0.88 + dopamine * 0.08 - cortisol * 0.12, 0.65, 0.98)
        max_tokens = int(420 + d.energy * 360 - d.cognitive_load * 140)
        retrieval_limit = 7 if (norepinephrine > 0.55 or self.state.caution > 0.35) else 5
        require_critic = cortisol >= 0.42 or self.state.caution >= 0.4 or self.state.arousal >= 0.72
        salience_threshold = _clamp(0.28 - norepinephrine * 0.10 + d.cognitive_load * 0.08, 0.12, 0.45)

        return Neuromodulation(
            dopamine=dopamine,
            cortisol=cortisol,
            norepinephrine=norepinephrine,
            serotonin=serotonin,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max(220, max_tokens),
            retrieval_limit=retrieval_limit,
            require_critic=require_critic,
            salience_threshold=salience_threshold,
        )

    def snapshot(self) -> dict[str, float]:
        return {k: round(float(v), 4) for k, v in asdict(self.state).items()}
