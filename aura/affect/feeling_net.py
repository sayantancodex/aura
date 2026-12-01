import math
import random
from typing import Any, Optional

from aura.affect.drives import clamp
from aura.storage.db import BrainDatabase

CATEGORIES_ORDER: tuple[str, ...] = (
    "Happiness & joy",
    "Sadness & grief",
    "Anger & hostility",
    "Fear & anxiety",
    "Love & attachment",
    "Shame & self-conscious feelings",
    "Surprise & curiosity",
    "Calm & peacefulness",
    "Motivation & achievement",
    "Boredom & disengagement",
    "Social & interpersonal feelings",
    "Complex & mixed feelings",
    "Feelings about memory and experience",
    "Existential & philosophical feelings",
)

EMBED_PROJ_DIM = 32
CONTEXT_DIM = 14
INPUT_DIM = EMBED_PROJ_DIM + CONTEXT_DIM  # 46
HIDDEN_DIM = 24
OUTPUT_DIM = len(CATEGORIES_ORDER)  # 14


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(30.0, x))
        return 1.0 / (1.0 + z)
    z = math.exp(max(-30.0, x))
    return z / (1.0 + z)


def project_embedding(embedding: Optional[list[float]], dims: int = EMBED_PROJ_DIM) -> list[float]:
    """Fold an arbitrary-length embedding vector into a normalized fixed-width projection."""
    out = [0.0] * dims
    if not embedding:
        return out
    for idx, val in enumerate(embedding):
        out[idx % dims] += float(val)
    norm = math.sqrt(sum(v * v for v in out))
    if norm > 0.0:
        return [v / norm for v in out]
    return out


def build_feature_vector(
    embedding: Optional[list[float]],
    affect_dict: dict[str, float],
    drives_dict: dict[str, float],
    uncertainty: float,
    memory_count: int,
    memory_valence_mean: float,
    pos_neg_balance: float,
) -> list[float]:
    """Construct the 46-dim sensory + somatic + memory input vector for RecurrentFeelingNet."""
    proj = project_embedding(embedding, EMBED_PROJ_DIM)
    somatic = [
        clamp(float(affect_dict.get("valence", 0.0)), -1.0, 1.0),
        clamp(float(affect_dict.get("arousal", 0.1))),
        clamp(float(affect_dict.get("caution", 0.0))),
        clamp(float(affect_dict.get("familiarity", 0.0))),
        clamp(float(affect_dict.get("curiosity", 0.3))),
        clamp(float(affect_dict.get("frustration", 0.0))),
        clamp(float(drives_dict.get("energy", 1.0))),
        clamp(float(drives_dict.get("curiosity", 0.45))),
        clamp(float(drives_dict.get("social_rapport", 0.5))),
        clamp(float(drives_dict.get("cognitive_load", 0.1))),
        clamp(float(uncertainty)),
        clamp(memory_count / 5.0),
        clamp(memory_valence_mean, -1.0, 1.0),
        clamp(pos_neg_balance, -1.0, 1.0),
    ]
    return proj + somatic


class RecurrentFeelingNet:
    """Compact pure-Python Elman RNN (46 -> 24 recurrent -> 14 feeling categories)."""

    STATE_KEY = "feeling_net"

    def __init__(self, db: Optional[BrainDatabase] = None, seed: int = 42):
        self.db = db
        self.rng = random.Random(seed)
        self.h: list[float] = [0.0] * HIDDEN_DIM
        self.train_steps: int = 0
        self.last_loss: float = 0.0
        self.replay_buffer: list[dict[str, Any]] = []

        saved = self.db.get_state(self.STATE_KEY) if self.db else None
        if isinstance(saved, dict) and self._load_state(saved):
            return

        self._init_weights()
        self._bootstrap_priors()
        self._save()

    def _init_weights(self) -> None:
        scale_x = math.sqrt(1.0 / INPUT_DIM)
        scale_h = math.sqrt(1.0 / HIDDEN_DIM)
        self.wx = [
            [self.rng.gauss(0.0, scale_x) for _ in range(INPUT_DIM)]
            for _ in range(HIDDEN_DIM)
        ]
        # Slight positive diagonal inertia so mood states carry smoothly across turns.
        self.wh = [
            [
                (0.28 if i == j else self.rng.gauss(0.0, scale_h * 0.4))
                for j in range(HIDDEN_DIM)
            ]
            for i in range(HIDDEN_DIM)
        ]
        self.bh = [0.0] * HIDDEN_DIM
        self.wy = [
            [self.rng.gauss(0.0, scale_h) for _ in range(HIDDEN_DIM)]
            for _ in range(OUTPUT_DIM)
        ]
        self.by = [-0.6] * OUTPUT_DIM

    def _load_state(self, saved: dict[str, Any]) -> bool:
        try:
            wx = saved["wx"]
            wh = saved["wh"]
            bh = saved["bh"]
            wy = saved["wy"]
            by = saved["by"]
            h = saved["h"]
            if (
                len(wx) == HIDDEN_DIM
                and len(wx[0]) == INPUT_DIM
                and len(wh) == HIDDEN_DIM
                and len(wy) == OUTPUT_DIM
                and len(h) == HIDDEN_DIM
            ):
                self.wx = [[float(v) for v in row] for row in wx]
                self.wh = [[float(v) for v in row] for row in wh]
                self.bh = [float(v) for v in bh]
                self.wy = [[float(v) for v in row] for row in wy]
                self.by = [float(v) for v in by]
                self.h = [float(v) for v in h]
                self.train_steps = int(saved.get("train_steps", 0))
                self.last_loss = float(saved.get("last_loss", 0.0))
                self.replay_buffer = list(saved.get("replay_buffer", []))[-40:]
                return True
        except (KeyError, TypeError, ValueError, IndexError):
            return False
        return False

    def _save(self) -> None:
        if self.db is None:
            return
        self.db.set_state(
            self.STATE_KEY,
            {
                "wx": self.wx,
                "wh": self.wh,
                "bh": self.bh,
                "wy": self.wy,
                "by": self.by,
                "h": list(self.h),
                "train_steps": self.train_steps,
                "last_loss": round(self.last_loss, 5),
                "replay_buffer": self.replay_buffer[-40:],
            },
        )

    def _forward(self, x: list[float], prev_h: list[float]) -> tuple[list[float], list[float]]:
        new_h = [0.0] * HIDDEN_DIM
        for i in range(HIDDEN_DIM):
            acc = self.bh[i]
            wx_row = self.wx[i]
            wh_row = self.wh[i]
            for j in range(INPUT_DIM):
                acc += wx_row[j] * x[j]
            for j in range(HIDDEN_DIM):
                acc += wh_row[j] * prev_h[j]
            new_h[i] = math.tanh(max(-12.0, min(12.0, acc)))

        probs = [0.0] * OUTPUT_DIM
        for k in range(OUTPUT_DIM):
            acc = self.by[k]
            wy_row = self.wy[k]
            for i in range(HIDDEN_DIM):
                acc += wy_row[i] * new_h[i]
            probs[k] = _sigmoid(acc)
        return new_h, probs

    def step(self, x: list[float], persist: bool = True) -> dict[str, float]:
        """Advance recurrent latent mood state h_t and return 14 category activations."""
        new_h, probs = self._forward(x, self.h)
        self.h = new_h
        if persist:
            self._save()
        return {cat: round(probs[i], 4) for i, cat in enumerate(CATEGORIES_ORDER)}

    def relax_latent(self, factor: float = 0.90) -> None:
        """Gently relax recurrent mood vector toward neutral during DMN idle ticks."""
        self.h = [v * factor for v in self.h]
        self._save()

    def train_step(
        self,
        x: list[float],
        target: list[float],
        prev_h: Optional[list[float]] = None,
        lr: float = 0.05,
        weight_decay: float = 1e-4,
    ) -> float:
        """Single supervised BCE + clipped-gradient update through output and recurrent hidden layer."""
        h_in = prev_h if prev_h is not None else [0.0] * HIDDEN_DIM
        h_out, probs = self._forward(x, h_in)

        eps = 1e-6
        loss = 0.0
        dz = [0.0] * OUTPUT_DIM
        for k in range(OUTPUT_DIM):
            y = clamp(target[k])
            p = probs[k]
            loss -= y * math.log(p + eps) + (1.0 - y) * math.log(1.0 - p + eps)
            dz[k] = (p - y) / OUTPUT_DIM
        loss /= OUTPUT_DIM

        # Backpropagate to hidden state before updating Wy.
        dh = [0.0] * HIDDEN_DIM
        for i in range(HIDDEN_DIM):
            grad = 0.0
            for k in range(OUTPUT_DIM):
                grad += self.wy[k][i] * dz[k]
            dh[i] = max(-1.0, min(1.0, grad * (1.0 - h_out[i] * h_out[i])))

        # Update output layer Wy, by.
        for k in range(OUTPUT_DIM):
            g = dz[k]
            self.by[k] -= lr * g
            wy_row = self.wy[k]
            for i in range(HIDDEN_DIM):
                wy_row[i] -= lr * (g * h_out[i] + weight_decay * wy_row[i])

        # Update recurrent input/hidden weights Wx, Wh, bh.
        for i in range(HIDDEN_DIM):
            g = dh[i]
            self.bh[i] -= lr * g
            wx_row = self.wx[i]
            wh_row = self.wh[i]
            for j in range(INPUT_DIM):
                wx_row[j] -= lr * (g * x[j] + weight_decay * wx_row[j])
            for j in range(HIDDEN_DIM):
                wh_row[j] -= lr * (g * h_in[j] + weight_decay * wh_row[j])

        self.train_steps += 1
        self.last_loss = loss
        return loss

    def record_experience(
        self,
        x: list[float],
        target_by_category: dict[str, float],
        rpe: float = 0.0,
    ) -> None:
        """Buffer a turn's feature vector + soft targets for sleep replay training."""
        target = [clamp(float(target_by_category.get(cat, 0.05))) for cat in CATEGORIES_ORDER]
        self.replay_buffer.append(
            {
                "x": [round(v, 4) for v in x],
                "y": [round(v, 4) for v in target],
                "prev_h": [round(v, 4) for v in self.h],
                "rpe": round(float(rpe), 4),
            }
        )
        self.replay_buffer = self.replay_buffer[-40:]
        self._save()

    def train_sleep_replay(self, epochs: int = 4, lr: float = 0.04) -> dict[str, Any]:
        """Consolidate buffered experiences into neural weights via sleep replay."""
        if not self.replay_buffer:
            return {"steps": 0, "avg_loss": round(self.last_loss, 4)}

        total_loss = 0.0
        steps = 0
        for _ in range(epochs):
            for sample in self.replay_buffer:
                y = list(sample["y"])
                rpe = float(sample.get("rpe", 0.0))
                # Reward prediction error nudges interpersonal/achievement vs caution targets.
                if rpe > 0.1:
                    y[0] = clamp(y[0] + 0.12 * rpe)  # Happiness & joy
                    y[8] = clamp(y[8] + 0.10 * rpe)  # Motivation & achievement
                elif rpe < -0.1:
                    y[3] = clamp(y[3] + 0.12 * abs(rpe))  # Fear & anxiety (caution)
                total_loss += self.train_step(
                    sample["x"], y, prev_h=sample.get("prev_h"), lr=lr
                )
                steps += 1
        self._save()
        return {
            "steps": steps,
            "avg_loss": round(total_loss / max(1, steps), 4),
            "total_train_steps": self.train_steps,
        }

    def _bootstrap_priors(self) -> None:
        """Train initial priors on canonical somatic/affective prototypes to avoid cold-start noise."""
        zeros = [0.0] * EMBED_PROJ_DIM

        def make_vec(
            val=0.0, aro=0.1, cau=0.0, fam=0.0, cur=0.3, fru=0.0,
            ene=0.9, d_cur=0.45, rap=0.5, load=0.1, unc=0.5, mem=0.0, m_val=0.0, bal=0.0,
        ) -> list[float]:
            return zeros + [val, aro, cau, fam, cur, fru, ene, d_cur, rap, load, unc, mem, m_val, bal]

        prototypes: list[tuple[list[float], dict[int, float]]] = [
            (make_vec(val=0.7, aro=0.5, cur=0.4, rap=0.8, bal=0.8), {0: 0.9, 4: 0.7, 8: 0.6, 10: 0.6}),
            (make_vec(val=-0.6, aro=0.25, cau=0.3, rap=0.35, bal=-0.6), {1: 0.85, 5: 0.45}),
            (make_vec(val=-0.8, aro=0.85, cau=0.5, fru=0.7, rap=0.2, bal=-0.9), {2: 0.9, 3: 0.5, 10: 0.6}),
            (make_vec(val=-0.4, aro=0.7, cau=0.75, fru=0.3, unc=0.8, bal=-0.4), {3: 0.9, 5: 0.55}),
            (make_vec(val=0.55, aro=0.35, fam=0.7, rap=0.85, mem=0.6, bal=0.5), {4: 0.85, 10: 0.8, 12: 0.65}),
            (make_vec(val=-0.35, aro=0.4, cau=0.55, fru=0.5, unc=0.7, bal=-0.4), {5: 0.85, 3: 0.55}),
            (make_vec(val=0.15, aro=0.55, cur=0.85, d_cur=0.85, unc=0.65), {6: 0.9, 8: 0.55, 13: 0.5}),
            (make_vec(val=0.1, aro=0.1, cau=0.05, ene=0.95, load=0.05, unc=0.3), {7: 0.9}),
            (make_vec(val=0.45, aro=0.5, cur=0.7, ene=0.9, d_cur=0.75, unc=0.3), {8: 0.9, 0: 0.55}),
            (make_vec(val=-0.1, aro=0.1, ene=0.15, d_cur=0.15, load=0.8), {9: 0.9}),
            (make_vec(val=0.0, aro=0.6, cau=0.45, fru=0.35, mem=0.6, m_val=-0.4, bal=0.4), {11: 0.85, 12: 0.7}),
            (make_vec(val=0.3, aro=0.4, fam=0.8, mem=0.9, m_val=-0.3, bal=0.5), {12: 0.9, 0: 0.55, 11: 0.5}),
            (make_vec(val=0.1, aro=0.45, cur=0.8, d_cur=0.85, unc=0.75, mem=0.3), {13: 0.85, 6: 0.75}),
        ]

        for _ in range(25):
            for x, active in prototypes:
                y = [0.05] * OUTPUT_DIM
                for idx, val in active.items():
                    y[idx] = val
                self.train_step(x, y, prev_h=[0.0] * HIDDEN_DIM, lr=0.12)
        self.h = [0.0] * HIDDEN_DIM

    def snapshot(self) -> dict[str, Any]:
        latent_norm = math.sqrt(sum(v * v for v in self.h))
        _, probs = self._forward([0.0] * INPUT_DIM, self.h)
        return {
            "architecture": f"{INPUT_DIM}->{HIDDEN_DIM}(RNN)->{OUTPUT_DIM}",
            "train_steps": self.train_steps,
            "last_loss": round(self.last_loss, 4),
            "latent_norm": round(latent_norm, 4),
            "replay_buffer_size": len(self.replay_buffer),
            "category_probs": {
                cat: round(probs[i], 3) for i, cat in enumerate(CATEGORIES_ORDER)
            },
        }
