import threading
import time
from typing import Any, Optional

from aura.affect.drives import Homeostasis
from aura.affect.emotion_engine import EmotionEngine, count_affect_cues
from aura.config import DMN_TICK_SECONDS, SLEEP_IDLE_SECONDS
from aura.memory.hippocampus import Hippocampus
from aura.storage.db import BrainDatabase
from aura.unconscious.consolidation import SleepConsolidator


class Subconscious:
    """Default Mode Network (DMN): feedback trend tracking + async background cognition."""

    STATE_KEY = "subconscious"

    def __init__(
        self,
        db: Optional[BrainDatabase] = None,
        affect: Optional[EmotionEngine] = None,
        drives: Optional[Homeostasis] = None,
        hippocampus: Optional[Hippocampus] = None,
        consolidator: Optional[SleepConsolidator] = None,
        llm: Any = None,
        log: Any = None,
        feelings: Optional[Any] = None,
    ):
        self.db = db
        self.affect = affect
        self.drives = drives
        self.hippocampus = hippocampus
        self.consolidator = consolidator
        self.llm = llm
        self.log = log
        self.feelings = feelings

        saved = self.db.get_state(self.STATE_KEY) if self.db else None
        if isinstance(saved, dict):
            self.counts = {
                "positive_feedback": int(saved.get("positive_feedback", 0)),
                "negative_feedback": int(saved.get("negative_feedback", 0)),
                "turns": int(saved.get("turns", 0)),
            }
        else:
            self.counts = {"positive_feedback": 0, "negative_feedback": 0, "turns": 0}

        self._last_activity = time.time()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_replayed_id: Optional[int] = None

    def _save(self) -> None:
        if self.db is not None:
            self.db.set_state(self.STATE_KEY, self.counts)

    def record_activity(self) -> None:
        self._last_activity = time.time()

    def update(self, text: str, appraisal: dict[str, Any]) -> dict[str, Any]:
        """Update subconscious feedback counters synchronously on each user turn."""
        self.record_activity()
        pos, neg = count_affect_cues(text)
        self.counts["turns"] += 1
        if pos > neg:
            self.counts["positive_feedback"] += 1
        elif neg > 0:
            self.counts["negative_feedback"] += 1

        p = self.counts["positive_feedback"]
        n = self.counts["negative_feedback"]
        total = p + n
        if not total:
            trend = "mixed"
        elif p / total > 0.65:
            trend = "mostly positive"
        elif n / total > 0.65:
            trend = "mostly negative"
        else:
            trend = "mixed"

        self._save()
        return {
            "feedback_trend": trend,
            "observations": dict(self.counts),
            "importance": appraisal.get("importance", 0.0),
        }

    def enqueue_thought(self, kind: str, content: str, salience: float = 0.45) -> Optional[int]:
        if self.db is None or not content.strip():
            return None
        return self.db.execute(
            "INSERT INTO thought_queue(ts, kind, content, salience, consumed) VALUES (?, ?, ?, ?, 0)",
            (time.time(), kind, content.strip(), float(salience)),
        )

    def pending_thoughts(self, limit: int = 3, consume: bool = False) -> list[dict[str, Any]]:
        if self.db is None:
            return []
        rows = self.db.fetchall(
            """
            SELECT id, ts, kind, content, salience
            FROM thought_queue
            WHERE consumed = 0
            ORDER BY salience DESC, ts DESC
            LIMIT ?
            """,
            (limit,),
        )
        items = [dict(r) for r in rows]
        if consume and items:
            ids = ",".join("?" for _ in items)
            self.db.execute(
                f"UPDATE thought_queue SET consumed = 1 WHERE id IN ({ids})",
                tuple(item["id"] for item in items),
            )
        return items

    def tick(self, force_sleep_check: bool = False) -> dict[str, Any]:
        """Execute one Default Mode Network background cycle (decay, replay, optional sleep)."""
        idle_seconds = time.time() - self._last_activity
        actions: dict[str, Any] = {"idle_seconds": round(idle_seconds, 2), "replayed": False}

        if self.affect is not None:
            self.affect.decay_idle()
        if self.feelings is not None and hasattr(self.feelings, "relax_idle"):
            self.feelings.relax_idle()
        if self.drives is not None:
            self.drives.recover()

        # Spontaneous memory replay: surface salient unconsolidated episode as an internal thought.
        if self.hippocampus is not None and self.db is not None:
            candidates = self.hippocampus.unconsolidated(limit=1)
            if candidates:
                ep = candidates[0]
                if ep["id"] != self._last_replayed_id and float(ep["importance"]) >= 0.3:
                    self._last_replayed_id = ep["id"]
                    self.enqueue_thought(
                        kind="memory_replay",
                        content=f"Associative replay of episode #{ep['id']}: {ep['user_text'][:100]}",
                        salience=min(0.85, 0.35 + float(ep["importance"]) * 0.5),
                    )
                    actions["replayed"] = True

        if (idle_seconds >= SLEEP_IDLE_SECONDS or force_sleep_check) and self.consolidator is not None:
            report = self.consolidator.consolidate(llm=self.llm)
            if report.get("consolidated_episodes", 0) > 0 and self.drives is not None:
                self.drives.rest()
            actions["sleep"] = report

        if self.log is not None and (actions["replayed"] or "sleep" in actions):
            self.log.info("DMN tick | %s", actions)

        return actions

    def start(self, interval: float = DMN_TICK_SECONDS) -> None:
        """Start the background DMN daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.wait(timeout=max(0.5, interval)):
                try:
                    self.tick()
                except Exception:
                    # Background cognition must never crash the main interactive session.
                    pass

        self._thread = threading.Thread(target=_loop, name="aura-dmn", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
