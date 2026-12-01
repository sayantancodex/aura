from dataclasses import asdict
import re
from typing import Any, Optional

from aura.affect.drives import DriveState, clamp
from aura.affect.emotion_engine import AffectState, NEGATION_WORDS, count_affect_cues
from aura.affect.feeling_net import (
    CATEGORIES_ORDER,
    RecurrentFeelingNet,
    build_feature_vector,
)
from aura.storage.db import BrainDatabase

FEELING_TAXONOMY: dict[str, tuple[str, ...]] = {
    "Happiness & joy": (
        "Happiness",
        "Joy",
        "Delight",
        "Pleasure",
        "Bliss",
        "Euphoria",
        "Excitement",
        "Cheerfulness",
        "Contentment",
        "Satisfaction",
        "Amusement",
        "Relief",
        "Gratitude",
        "Pride",
        "Triumph",
        "Elation",
        "Hopefulness",
        "Optimism",
        "Fulfillment",
        "Peacefulness",
    ),
    "Sadness & grief": (
        "Sadness",
        "Sorrow",
        "Grief",
        "Heartbreak",
        "Melancholy",
        "Disappointment",
        "Despair",
        "Hopelessness",
        "Loneliness",
        "Emptiness",
        "Dejection",
        "Regret",
        "Gloom",
        "Misery",
        "Homesickness",
        "Nostalgia",
        "Longing",
        "Yearning",
        "Resignation",
        "Wistfulness",
    ),
    "Anger & hostility": (
        "Anger",
        "Irritation",
        "Annoyance",
        "Frustration",
        "Rage",
        "Fury",
        "Resentment",
        "Bitterness",
        "Indignation",
        "Outrage",
        "Hostility",
        "Contempt",
        "Hatred",
        "Envy",
        "Jealousy",
        "Impatience",
        "Defiance",
        "Vengefulness",
        "Disgust",
        "Scorn",
    ),
    "Fear & anxiety": (
        "Fear",
        "Anxiety",
        "Worry",
        "Nervousness",
        "Panic",
        "Terror",
        "Dread",
        "Apprehension",
        "Uneasiness",
        "Insecurity",
        "Suspicion",
        "Paranoia",
        "Vulnerability",
        "Overwhelm",
        "Stress",
        "Tension",
        "Alarm",
        "Helplessness",
        "Uncertainty",
        "Inadequacy",
    ),
    "Love & attachment": (
        "Love",
        "Affection",
        "Fondness",
        "Tenderness",
        "Adoration",
        "Compassion",
        "Empathy",
        "Sympathy",
        "Care",
        "Trust",
        "Attachment",
        "Devotion",
        "Intimacy",
        "Warmth",
        "Closeness",
        "Admiration",
        "Appreciation",
        "Belonging",
        "Protectiveness",
        "Acceptance",
    ),
    "Shame & self-conscious feelings": (
        "Shame",
        "Guilt",
        "Embarrassment",
        "Humiliation",
        "Awkwardness",
        "Self-consciousness",
        "Insecurity",
        "Self-doubt",
        "Regret",
        "Remorse",
        "Inferiority",
        "Unworthiness",
        "Exposure",
        "Vulnerability",
        "Self-disappointment",
        "Self-loathing",
        "Social anxiety",
        "Pride",
        "Confidence",
        "Self-respect",
    ),
    "Surprise & curiosity": (
        "Surprise",
        "Astonishment",
        "Amazement",
        "Wonder",
        "Curiosity",
        "Fascination",
        "Interest",
        "Intrigue",
        "Bewilderment",
        "Confusion",
        "Perplexity",
        "Shock",
        "Disbelief",
        "Anticipation",
        "Suspense",
        "Uncertainty",
        "Discovery",
        "Enthusiasm",
        "Absorption",
        "Awe",
    ),
    "Calm & peacefulness": (
        "Calmness",
        "Serenity",
        "Tranquility",
        "Relaxation",
        "Ease",
        "Comfort",
        "Safety",
        "Reassurance",
        "Peace",
        "Groundedness",
        "Stability",
        "Security",
        "Stillness",
        "Composure",
        "Relief",
        "Acceptance",
        "Patience",
        "Mindfulness",
        "Balance",
        "Trust",
    ),
    "Motivation & achievement": (
        "Determination",
        "Motivation",
        "Ambition",
        "Confidence",
        "Courage",
        "Bravery",
        "Persistence",
        "Resolve",
        "Drive",
        "Inspiration",
        "Empowerment",
        "Competence",
        "Achievement",
        "Mastery",
        "Commitment",
        "Readiness",
        "Focus",
        "Resilience",
        "Agency",
        "Purposefulness",
    ),
    "Boredom & disengagement": (
        "Boredom",
        "Apathy",
        "Indifference",
        "Disinterest",
        "Weariness",
        "Fatigue",
        "Exhaustion",
        "Tedium",
        "Restlessness",
        "Listlessness",
        "Detachment",
        "Disconnection",
        "Emotional numbness",
        "Emptiness",
        "Lack of motivation",
        "Dissatisfaction",
        "Friction",
        "Stagnation",
        "Burnout",
        "Drainedness",
    ),
    "Social & interpersonal feelings": (
        "Acceptance",
        "Rejection",
        "Inclusion",
        "Exclusion",
        "Connection",
        "Alienation",
        "Appreciation",
        "Neglect",
        "Respect",
        "Disrespect",
        "Trust",
        "Distrust",
        "Loyalty",
        "Betrayal",
        "Closeness",
        "Distance",
        "Affiliation",
        "Competition",
        "Cooperation",
        "Social comfort",
    ),
    "Complex & mixed feelings": (
        "Bittersweetness",
        "Ambivalence",
        "Conflictedness",
        "Emotional overwhelm",
        "Emotional tenderness",
        "Awe",
        "Nostalgia",
        "Schadenfreude",
        "Compassionate sorrow",
        "Guilty pleasure",
        "Hopeful fear",
        "Reluctance",
        "Resigned acceptance",
        "Loving frustration",
        "Proud sadness",
        "Relief mixed with guilt",
        "Anticipatory grief",
        "Emotional vulnerability",
        "Inner conflict",
        "Emotional exhaustion",
    ),
    "Feelings about memory and experience": (
        "Remembrance",
        "Nostalgia",
        "Familiarity",
        "Déjà vu",
        "Sentimentality",
        "Regret",
        "Remorse",
        "Longing",
        "Missing someone",
        "Comfort from memory",
        "Painful recollection",
        "Emotional attachment to a place",
        "Emotional attachment to an object",
        "Reconciliation",
        "Closure",
        "Unresolvedness",
        "Bittersweet remembrance",
        "Personal significance",
        "Meaningfulness",
        "Emotional resonance",
    ),
    "Existential & philosophical feelings": (
        "Awe",
        "Wonder",
        "Meaningfulness",
        "Meaninglessness",
        "Existential anxiety",
        "Freedom",
        "Responsibility",
        "Alienation",
        "Transcendence",
        "Reverence",
        "Humility",
        "Insignificance",
        "Purpose",
        "Acceptance of uncertainty",
        "Mortality awareness",
        "Spiritual elevation",
        "Existential dread",
        "Inner peace",
        "Self-transcendence",
        "Connectedness",
    ),
}

# Lexical cues mapping text signals to specific feeling entries + category polarity.
LEXICAL_FEELING_CUES: dict[str, tuple[str, ...]] = {
    "Happiness": ("happy", "glad", "cheerful", "joy", "joyful", "delight", "bliss", "awesome"),
    "Gratitude": ("thanks", "thank", "grateful", "appreciate", "appreciated"),
    "Pride": ("proud", "nailed", "accomplished", "achieved", "triumph"),
    "Relief": ("fixed", "resolved", "whew", "phew", "relief", "relieved", "worked"),
    "Sadness": ("sad", "sorrow", "grief", "heartbreak", "lonely", "loneliness", "miss", "cry"),
    "Disappointment": ("disappointed", "disappointing", "letdown", "underwhelming"),
    "Regret": ("regret", "remorse", "sorry", "mistake", "shouldnt", "shouldn't"),
    "Nostalgia": ("nostalgia", "nostalgic", "memories", "back then", "remember when"),
    "Anger": ("angry", "mad", "furious", "rage", "outrage", "pissed"),
    "Frustration": ("frustrated", "frustrating", "annoying", "annoyed", "stuck", "broken", "crash", "error"),
    "Hatred": ("hate", "hatred", "despise", "loathe", "disgust", "worst", "trash", "garbage"),
    "Fear": ("afraid", "scared", "scary", "fear", "terrified", "terror", "panic", "dread"),
    "Anxiety": ("anxious", "anxiety", "worried", "worry", "nervous", "stressed", "stress", "overwhelmed"),
    "Suspicion": ("suspicious", "suspicion", "distrust", "sketchy", "paranoia"),
    "Love": ("love", "adore", "adoration", "affection", "fond", "warmth", "care"),
    "Trust": ("trust", "reliable", "depend", "faithful", "loyal"),
    "Empathy": ("empathy", "compassion", "sympathy", "understand you", "feel for"),
    "Shame": ("shame", "ashamed", "guilt", "guilty", "embarrassed", "humiliated"),
    "Self-doubt": ("useless", "inadequate", "worthless", "unworthy", "fail", "failed", "inferior"),
    "Curiosity": ("curious", "curiosity", "wonder", "fascinated", "intriguing", "why", "how", "explore"),
    "Confusion": ("confused", "confusion", "bewildered", "perplexed", "what", "huh"),
    "Awe": ("awe", "amazing", "astonishing", "mindblown", "transcendence", "profound"),
    "Calmness": ("calm", "peace", "peaceful", "serene", "relaxed", "chill", "steady", "still"),
    "Determination": ("determine", "determined", "motivated", "focus", "focused", "build", "create", "solve"),
    "Boredom": ("bored", "boring", "tedious", "tired", "exhausted", "burnout", "weary", "drained"),
    "Rejection": ("reject", "rejected", "exclude", "ignored", "neglect", "betrayal", "betrayed"),
    "Connection": ("connected", "connection", "belong", "together", "friend", "bro", "buddy"),
    "Meaningfulness": ("meaning", "purpose", "existence", "conscious", "consciousness", "universe", "soul"),
    "Existential anxiety": ("meaningless", "mortality", "insignificant", "void", "existential"),
}

NEGATIVE_LEXICAL_FEELINGS = {
    "Sadness",
    "Sorrow",
    "Grief",
    "Disappointment",
    "Anger",
    "Frustration",
    "Hostility",
    "Hatred",
    "Fear",
    "Anxiety",
    "Apprehension",
    "Worry",
    "Uneasiness",
    "Suspicion",
    "Shame",
    "Guilt",
    "Self-doubt",
    "Self-disappointment",
    "Confusion",
    "Boredom",
    "Weariness",
    "Fatigue",
    "Friction",
    "Rejection",
    "Distrust",
    "Alienation",
    "Distance",
    "Resentment",
    "Lack of motivation",
    "Meaninglessness",
    "Existential anxiety",
    "Painful recollection",
    "Emotional exhaustion",
    "Emotional overwhelm",
}

POSITIVE_HEDONIC_FEELINGS = {
    "Happiness",
    "Joy",
    "Delight",
    "Pleasure",
    "Satisfaction",
    "Relief",
    "Gratitude",
    "Pride",
    "Excitement",
    "Cheerfulness",
    "Contentment",
    "Love",
    "Affection",
    "Empathy",
    "Warmth",
    "Trust",
    "Care",
    "Confidence",
    "Calmness",
    "Composure",
    "Safety",
    "Acceptance",
}

OPPOSITE_ON_NEGATION: dict[str, str] = {
    "Happiness": "Sadness",
    "Gratitude": "Resentment",
    "Pride": "Self-disappointment",
    "Relief": "Frustration",
    "Love": "Distance",
    "Trust": "Distrust",
    "Calmness": "Uneasiness",
    "Determination": "Lack of motivation",
    "Connection": "Alienation",
    "Meaningfulness": "Meaninglessness",
    "Sadness": "Calmness",
    "Fear": "Safety",
    "Anxiety": "Calmness",
    "Anger": "Composure",
    "Hatred": "Acceptance",
}


def _build_feeling_index() -> dict[str, tuple[str, ...]]:
    index: dict[str, list[str]] = {}
    for category, items in FEELING_TAXONOMY.items():
        for name in items:
            index.setdefault(name, []).append(category)
    return {name: tuple(cats) for name, cats in index.items()}


FEELING_INDEX: dict[str, tuple[str, ...]] = _build_feeling_index()
TOTAL_TAXONOMY_ENTRIES = sum(len(v) for v in FEELING_TAXONOMY.values())


class FeelingEngine:
    """Computes nuanced active feeling states across AURA's 14-category taxonomy."""

    STATE_KEY = "feelings"

    def __init__(self, db: Optional[BrainDatabase] = None, decay: float = 0.72):
        self.db = db
        self.decay = decay
        self.net = RecurrentFeelingNet(db=self.db)
        saved = self.db.get_state(self.STATE_KEY) if self.db else None
        if isinstance(saved, dict) and isinstance(saved.get("intensities"), dict):
            self.intensities: dict[str, float] = {
                str(k): clamp(float(v))
                for k, v in saved["intensities"].items()
                if k in FEELING_INDEX
            }
        else:
            self.intensities = {"Curiosity": 0.35, "Calmness": 0.30}
        self._last_cat_probs: dict[str, float] = self.net.snapshot()["category_probs"]

    def _save(self) -> None:
        if self.db is not None:
            self.db.set_state(self.STATE_KEY, self.snapshot())

    def _boost(self, impulses: dict[str, float], name: str, amount: float) -> None:
        if name in FEELING_INDEX and amount > 0:
            impulses[name] = max(impulses.get(name, 0.0), clamp(amount))

    def _extract_lexical_impulses(self, text: str) -> dict[str, float]:
        tokens = re.findall(r"[a-z']+", text.lower())
        token_set = set(tokens)
        impulses: dict[str, float] = {}

        for feeling, cues in LEXICAL_FEELING_CUES.items():
            for i, tok in enumerate(tokens):
                if tok not in cues:
                    continue
                window = tokens[max(0, i - 4) : i]
                negated = any(w in NEGATION_WORDS for w in window)
                target = OPPOSITE_ON_NEGATION.get(feeling, feeling) if negated else feeling
                self._boost(impulses, target, 0.55 if not negated else 0.50)

        # Catch multi-word existential or memory phrases cleanly.
        lowered = text.lower()
        if "deja vu" in lowered or "déjà vu" in lowered:
            self._boost(impulses, "Déjà vu", 0.65)
        if "remember" in token_set or "earlier" in token_set or "before" in token_set:
            self._boost(impulses, "Remembrance", 0.38)
        if any(w in token_set for w in ("meaning", "purpose", "existence", "consciousness", "feelings")):
            self._boost(impulses, "Wonder", 0.45)
            self._boost(impulses, "Meaningfulness", 0.42)
        return impulses

    def _state_impulses(
        self,
        affect: AffectState,
        drives: DriveState,
        appraisal: dict[str, Any],
        memories: list[dict[str, Any]],
        facts: list[dict[str, Any]],
        uncertainty: float,
    ) -> dict[str, float]:
        imp: dict[str, float] = {}
        v = affect.valence
        r = affect.arousal
        c = affect.caution
        f = affect.familiarity
        q = affect.curiosity
        fru = affect.frustration
        outcome = float(appraisal.get("outcome_appraisal", 0.0))

        # 1. Happiness & joy
        if v > 0.15:
            self._boost(imp, "Satisfaction", 0.30 + v * 0.45)
            self._boost(imp, "Joy", 0.20 + v * 0.40)
            if r > 0.6:
                self._boost(imp, "Excitement", 0.30 + r * 0.35)
        if outcome > 0.25 and c < 0.25:
            self._boost(imp, "Relief", 0.35 + outcome * 0.35)

        # 2. Sadness & grief
        if v < -0.20 and r < 0.55:
            self._boost(imp, "Disappointment", 0.30 + abs(v) * 0.40)
            self._boost(imp, "Sadness", 0.25 + abs(v) * 0.35)

        # 3. Anger & hostility
        if fru > 0.20:
            self._boost(imp, "Frustration", 0.25 + fru * 0.60)
        if v < -0.45 and r > 0.60:
            self._boost(imp, "Hostility", 0.30 + abs(v) * 0.45)

        # 4. Fear & anxiety
        if c > 0.25:
            self._boost(imp, "Apprehension", 0.25 + c * 0.45)
        if c > 0.40 and r > 0.55:
            self._boost(imp, "Anxiety", 0.28 + c * 0.45)
        if uncertainty > 0.60:
            self._boost(imp, "Uncertainty", 0.25 + (uncertainty - 0.5) * 0.70)

        # 5. Love, attachment & 11. Social feelings
        if drives.social_rapport > 0.58 and v >= 0:
            self._boost(imp, "Warmth", 0.25 + (drives.social_rapport - 0.5) * 0.65)
            self._boost(imp, "Trust", 0.25 + (drives.social_rapport - 0.5) * 0.60)
        if drives.social_rapport < 0.40 or (v < -0.4 and f > 0.2):
            self._boost(imp, "Rejection", 0.30 + abs(min(0.0, v)) * 0.40)
            self._boost(imp, "Distrust", 0.25 + c * 0.45)

        # 6. Shame & self-conscious feelings
        if fru > 0.25 and c > 0.25:
            self._boost(imp, "Self-doubt", 0.25 + min(fru, c) * 0.55)
        if v > 0.35 and uncertainty < 0.45:
            self._boost(imp, "Confidence", 0.30 + v * 0.35)

        # 7. Surprise & curiosity
        if q > 0.35 or drives.curiosity > 0.50:
            self._boost(imp, "Curiosity", 0.25 + max(q, drives.curiosity) * 0.45)
            self._boost(imp, "Interest", 0.25 + drives.curiosity * 0.35)

        # 8. Calm & peacefulness
        if abs(v) < 0.35 and r < 0.35 and c < 0.20 and fru < 0.15:
            self._boost(imp, "Calmness", 0.40 + (0.35 - r) * 0.70)
            self._boost(imp, "Composure", 0.35)

        # 9. Motivation & achievement
        if drives.energy > 0.70 and drives.curiosity > 0.45 and v >= 0:
            self._boost(imp, "Focus", 0.30 + drives.energy * 0.25)
            self._boost(imp, "Determination", 0.25 + drives.curiosity * 0.30)

        # 10. Boredom & disengagement
        if drives.energy < 0.35:
            self._boost(imp, "Fatigue", 0.40 + (0.35 - drives.energy))
            self._boost(imp, "Weariness", 0.35 + (0.35 - drives.energy))
        if drives.cognitive_load > 0.60:
            self._boost(imp, "Emotional exhaustion" if r > 0.6 else "Friction", 0.30 + drives.cognitive_load * 0.40)

        # 13. Feelings about memory & experience
        if memories:
            top_mem = memories[0]
            self._boost(imp, "Familiarity", 0.25 + min(0.50, f * 0.65 + len(memories) * 0.06))
            self._boost(imp, "Remembrance", 0.25 + min(0.45, len(memories) * 0.10))
            if int(top_mem.get("recall_count", 0)) >= 2:
                self._boost(imp, "Déjà vu", 0.30 + min(0.35, int(top_mem["recall_count"]) * 0.07))
            mem_val = float(top_mem.get("valence", 0.0))
            if mem_val < -0.20 and v > 0.15:
                self._boost(imp, "Closure", 0.55)
                self._boost(imp, "Bittersweet remembrance", 0.48)
            elif mem_val < -0.25 and v < -0.15:
                self._boost(imp, "Painful recollection", 0.45 + abs(mem_val) * 0.30)
            elif mem_val > 0.25 and abs(v) > 0.20:
                self._boost(imp, "Emotional resonance", 0.40 + mem_val * 0.35)
        if facts:
            self._boost(imp, "Groundedness", 0.25 + min(0.35, len(facts) * 0.08))

        # 12. Complex & mixed state triggers (overwhelm); lexical+somatic conflict handled in update().
        if r > 0.72 and c > 0.35 and drives.cognitive_load > 0.40:
            self._boost(imp, "Emotional overwhelm", 0.50)

        # 14. Existential & philosophical feelings
        if uncertainty > 0.50 and c < 0.25 and drives.curiosity > 0.55:
            self._boost(imp, "Acceptance of uncertainty", 0.38)

        return imp

    def update(
        self,
        text: str,
        appraisal: dict[str, Any],
        affect: AffectState,
        drives: DriveState,
        memories: list[dict[str, Any]],
        facts: list[dict[str, Any]],
        uncertainty: float,
        query_embedding: Optional[list[float]] = None,
        rpe: float = 0.0,
    ) -> dict[str, Any]:
        """Decay prior feelings, run RecurrentFeelingNet + symbolic fusion, and persist."""
        lexical = self._extract_lexical_impulses(text)
        somatic = self._state_impulses(affect, drives, appraisal, memories, facts, uncertainty)

        pos_c, neg_c = count_affect_cues(text)
        mem_val_mean = (
            sum(float(m.get("valence", 0.0)) for m in memories) / len(memories)
            if memories
            else 0.0
        )
        features = build_feature_vector(
            embedding=query_embedding,
            affect_dict=asdict(affect),
            drives_dict=asdict(drives),
            uncertainty=uncertainty,
            memory_count=len(memories),
            memory_valence_mean=mem_val_mean,
            pos_neg_balance=clamp((pos_c - neg_c) / 3.0, -1.0, 1.0),
        )
        cat_probs = self.net.step(features, persist=False)
        self._last_cat_probs = cat_probs

        next_intensities: dict[str, float] = {}
        for name, val in self.intensities.items():
            decayed = val * self.decay
            if decayed >= 0.08:
                next_intensities[name] = round(decayed, 4)

        combined: dict[str, float] = {}
        for name in set(lexical) | set(somatic):
            impulse = max(lexical.get(name, 0.0), somatic.get(name, 0.0))
            if name in lexical and name in somatic:
                impulse = min(1.0, impulse + 0.15)
            # Neural recurrent category prior smoothly reinforces mood-congruent feelings.
            cat_prior = max(cat_probs.get(cat, 0.0) for cat in FEELING_INDEX[name])
            combined[name] = clamp(impulse + 0.18 * cat_prior)

        # If the recurrent network activates a category strongly without an explicit cue,
        # surface that category's anchor feeling.
        anchor_feelings = {
            "Happiness & joy": "Satisfaction",
            "Sadness & grief": "Sadness",
            "Anger & hostility": "Frustration",
            "Fear & anxiety": "Apprehension",
            "Love & attachment": "Warmth",
            "Shame & self-conscious feelings": "Self-doubt",
            "Surprise & curiosity": "Curiosity",
            "Calm & peacefulness": "Calmness",
            "Motivation & achievement": "Determination",
            "Boredom & disengagement": "Weariness",
            "Social & interpersonal feelings": "Trust",
            "Complex & mixed feelings": "Ambivalence",
            "Feelings about memory and experience": "Familiarity",
            "Existential & philosophical feelings": "Wonder",
        }
        for cat, prob in cat_probs.items():
            if prob >= 0.55:
                anchor = anchor_feelings.get(cat)
                if anchor:
                    combined[anchor] = max(combined.get(anchor, 0.0), prob * 0.72)

        # Synthesize complex/mixed feelings when genuinely positive hedonic and negative feelings co-occur.
        pos_hits = [k for k, val in combined.items() if k in POSITIVE_HEDONIC_FEELINGS and val >= 0.42]
        neg_hits = [k for k, val in combined.items() if k in NEGATIVE_LEXICAL_FEELINGS and val >= 0.42]
        if pos_hits and neg_hits:
            self._boost(combined, "Ambivalence", 0.62)
            self._boost(combined, "Conflictedness", 0.56)
            self._boost(combined, "Bittersweetness", 0.50)
            self._boost(combined, "Inner conflict", 0.48)

        for name, impulse in combined.items():
            merged = clamp(max(next_intensities.get(name, 0.0), impulse))
            if merged >= 0.10:
                next_intensities[name] = round(merged, 4)

        # Build category supervision targets for sleep replay plasticity.
        cat_targets = {cat: 0.05 for cat in CATEGORIES_ORDER}
        for name, val in combined.items():
            for cat in FEELING_INDEX[name]:
                cat_targets[cat] = max(cat_targets[cat], val)
        self.net.record_experience(features, cat_targets, rpe=rpe)

        # Keep the 18 strongest active feelings to avoid unbounded growth.
        ranked = sorted(next_intensities.items(), key=lambda kv: kv[1], reverse=True)[:18]
        self.intensities = dict(ranked)
        self._save()
        return self.snapshot()

    def relax_idle(self, rate: float = 0.92) -> None:
        """Gently decay active feelings and recurrent mood latent vector during idle ticks."""
        self.intensities = {
            k: round(v * rate, 4) for k, v in self.intensities.items() if v * rate >= 0.08
        }
        self.net.relax_latent(factor=rate)
        self._save()

    def consolidate_plasticity(self, epochs: int = 4) -> dict[str, Any]:
        """Train RecurrentFeelingNet on buffered turn experiences during sleep consolidation."""
        report = self.net.train_sleep_replay(epochs=epochs)
        self._last_cat_probs = self.net.snapshot()["category_probs"]
        self._save()
        return report

    def snapshot(self, top_n: int = 6) -> dict[str, Any]:
        ranked = sorted(self.intensities.items(), key=lambda kv: kv[1], reverse=True)
        top = [
            {
                "name": name,
                "intensity": round(float(score), 3),
                "categories": list(FEELING_INDEX[name]),
            }
            for name, score in ranked[:top_n]
            if name in FEELING_INDEX
        ]
        active_categories: list[str] = []
        for item in top:
            for cat in item["categories"]:
                if cat not in active_categories:
                    active_categories.append(cat)

        primary = top[0]["name"] if top else "Calmness"
        secondary = top[1]["name"] if len(top) > 1 else None
        mixed = any(
            "Complex & mixed feelings" in item["categories"]
            for item in top
            if item["intensity"] >= 0.35
        )
        net_snap = self.net.snapshot()
        net_snap["category_probs"] = self._last_cat_probs
        return {
            "primary": primary,
            "secondary": secondary,
            "mixed": mixed,
            "active_feelings": top,
            "active_categories": active_categories[:5],
            "intensities": dict(self.intensities),
            "neural": net_snap,
            "taxonomy_categories": len(FEELING_TAXONOMY),
            "taxonomy_entries": TOTAL_TAXONOMY_ENTRIES,
        }
