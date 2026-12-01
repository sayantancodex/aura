import hashlib
import json
import math
import re
from typing import Any, Optional

import requests

from aura.config import OLLAMA_EMBED_MODEL, OLLAMA_MODEL, OLLAMA_THINK, OLLAMA_URL


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def _hash_embedding(
    text: str,
    dims: int = 256,
    multi_granular: bool = True,
) -> list[float]:
    """Lightweight local n-gram hash vector used when Ollama embeddings are unavailable."""
    vec = [0.0] * dims
    tokens = re.findall(r"[a-z0-9']+", text.lower())
    if not tokens:
        return vec
    features: list[str] = []
    for tok in tokens:
        features.append(tok)
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                features.append(tok[i : i + 3])
            if multi_granular:
                features.append(f"s:{tok[:4]}")
                features.append(f"s:{tok[:5]}" if len(tok) >= 5 else f"s:{tok}")
                if len(tok) >= 5:
                    for i in range(len(tok) - 3):
                        features.append(f"q:{tok[i : i + 4]}")
    if multi_granular:
        for a, b in zip(tokens, tokens[1:]):
            features.append(f"bi:{a}_{b}")
    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dims
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0.0 else vec


def _extract_json(raw: str) -> Optional[dict[str, Any]]:
    """Parse JSON directly or extract the first JSON object from model output."""
    text = raw.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


class LanguageModel:
    """Ollama-backed language cortex for reasoning, structured inner tasks, and embeddings."""

    def __init__(
        self,
        model: str = OLLAMA_MODEL,
        embed_model: str = OLLAMA_EMBED_MODEL,
        url: str = OLLAMA_URL,
    ):
        self.model = model
        self.embed_model = embed_model
        self.base_url = url.rstrip("/")
        self.url = f"{self.base_url}/api/chat"
        self.embed_url = f"{self.base_url}/api/embed"
        self._embed_available: Optional[bool] = None

    def embed(self, text: str) -> list[float]:
        """Generate a normalized embedding via Ollama /api/embed with offline hash fallback."""
        cleaned = (text or "").strip()
        if not cleaned:
            return _hash_embedding("")
        if self._embed_available is False:
            return _hash_embedding(cleaned)
        try:
            resp = requests.post(
                self.embed_url,
                json={"model": self.embed_model, "input": cleaned},
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()
            embeddings = data.get("embeddings") or []
            if embeddings and isinstance(embeddings[0], list) and embeddings[0]:
                self._embed_available = True
                return [float(x) for x in embeddings[0]]
        except requests.RequestException:
            # Avoid repeated connection stalls when Ollama or the embed model is offline.
            self._embed_available = False
        except (ValueError, TypeError, KeyError):
            self._embed_available = False
        return _hash_embedding(cleaned)

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        timeout: int = 30,
    ) -> Optional[dict[str, Any]]:
        """Run a low-temperature structured JSON pass (appraisal, critic, consolidation)."""
        try:
            resp = requests.post(
                self.url,
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "format": "json",
                    "stream": False,
                    "think": False,
                    "options": {"temperature": temperature},
                },
                timeout=timeout,
            )
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
            return _extract_json(content)
        except (requests.RequestException, ValueError, KeyError, TypeError):
            return None

    def generate(
        self,
        workspace: dict[str, Any],
        conversation: list[dict[str, str]],
        modulation: Optional[dict[str, Any]] = None,
        policy: Optional[dict[str, Any]] = None,
        inner_monologue: Optional[dict[str, Any]] = None,
    ) -> str:
        """Generate the external response modulated by affect, policy, and executive critique."""
        mod = modulation or {}
        options = {
            "temperature": float(mod.get("temperature", 0.65)),
            "top_p": float(mod.get("top_p", 0.9)),
            "num_predict": int(mod.get("max_tokens", 700)),
        }
        policy_name = (policy or {}).get("policy", "direct_answer")
        policy_guidance = (policy or {}).get(
            "guidance", "Respond clearly and helpfully to the user's request."
        )

        feelings = workspace.get("feelings") or {}
        primary_feeling = feelings.get("primary", "Calmness")
        secondary_feeling = feelings.get("secondary")
        feeling_line = (
            f"{primary_feeling} (with {secondary_feeling})"
            if secondary_feeling
            else primary_feeling
        )

        system = (
            "You are AURA, a warm, grounded, brain-inspired AI assistant.\n"
            f"Current mood/feeling tone: {feeling_line}. Let your feelings, caution, and memories shape "
            "your tone, empathy, and pacing naturally—just as human moods shape speech implicitly.\n"
            "IMPORTANT: Speak like a natural person, NOT a telemetry log. Never recite raw decimal scores, "
            "JSON field names, policy identifiers (e.g. clarify_first), or internal module names unless "
            "the user explicitly asks to inspect your internal state.\n"
            "If directly asked whether you have real feelings or consciousness, be honest that your feelings "
            "are functional computational states rather than literal biological sentience.\n"
            f"GUIDANCE: {policy_guidance}\n"
            f"CONTEXT:\n{json.dumps(workspace, ensure_ascii=False)}"
        )
        if inner_monologue:
            system += (
                "\nPREFRONTAL INNER CRITIQUE (private guidance; do not echo verbatim):\n"
                + json.dumps(inner_monologue, ensure_ascii=False)
            )

        try:
            resp = requests.post(
                self.url,
                json={
                    "model": self.model,
                    "messages": [{"role": "system", "content": system}] + conversation[-8:],
                    "stream": False,
                    "think": OLLAMA_THINK,
                    "options": options,
                },
                timeout=120,
            )
            resp.raise_for_status()
            return resp.json()["message"]["content"]
        except requests.RequestException as exc:
            raise RuntimeError(f"Ollama connection failed at {self.url}: {exc}") from exc
