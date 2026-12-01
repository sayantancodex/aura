import argparse
import sys
import time
from pathlib import Path
from typing import Any, Optional

import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aura.brain import Brain
from aura.config import LOG_PATH, OLLAMA_MODEL, OLLAMA_URL
from aura.llm.language_model import LanguageModel


class OfflineStubLLM(LanguageModel):
    """Fallback stub when Ollama is unreachable or --offline is passed."""

    def __init__(self):
        super().__init__(model="offline-stub", embed_model="offline-hash", url=OLLAMA_URL)
        self._embed_available = False

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        timeout: int = 30,
    ) -> Optional[dict[str, Any]]:
        if "Prefrontal Executive" in system_prompt:
            return {
                "plan": "Inspect grounded memories and answer cautiously.",
                "risks_or_gaps": "Verify assumptions before recommending changes.",
                "inhibition_check": "State uncertainty transparently.",
            }
        if "sleep consolidation" in system_prompt:
            return {
                "facts": [
                    {
                        "category": "technical_solution",
                        "subject": "retry_helper",
                        "fact": "Exponential backoff resolved the production crash in the Python retry helper.",
                        "confidence": 0.90,
                        "source_id": 3,
                    }
                ],
                "self_reflection": "Consolidated a design, crash-diagnosis, and recovery cycle.",
            }
        return None

    def generate(
        self,
        workspace: dict[str, Any],
        conversation: list[dict[str, str]],
        modulation: Optional[dict[str, Any]] = None,
        policy: Optional[dict[str, Any]] = None,
        inner_monologue: Optional[dict[str, Any]] = None,
    ) -> str:
        pol = (policy or {}).get("policy", "direct_answer")
        temp = (modulation or {}).get("temperature", 0.0)
        return f"[offline {pol} | temp={temp}] Processed: {workspace['input']}"


def ollama_is_up(url: str = OLLAMA_URL) -> bool:
    try:
        resp = requests.get(f"{url.rstrip('/')}/api/tags", timeout=2)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def run_experiment(force_offline: bool = False, keep_db: bool = False) -> Path:
    logs_dir = ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    db_path = logs_dir / "experiment.sqlite3"
    report_path = logs_dir / "experiment_report.md"

    if not keep_db and db_path.exists():
        db_path.unlink()

    use_live = (not force_offline) and ollama_is_up()
    llm: Optional[LanguageModel] = None if use_live else OfflineStubLLM()
    mode_label = f"LIVE Ollama ({OLLAMA_MODEL})" if use_live else "Offline Stub (Ollama unreachable or --offline)"

    prompts = [
        "Hi AURA! Help me design a simple Python retry helper, in 3 sentences.",
        "Wait, my retry helper failed with a broken error and crashed in production!",
        "Remember our retry helper crash? How should we fix it safely in 3 sentences?",
        "Thanks, adding exponential backoff worked great and fixed it!",
    ]

    lines: list[str] = []

    def emit(line: str = "") -> None:
        print(line, flush=True)
        lines.append(line)

    emit(f"# AURA Cognitive Experiment Report")
    emit(f"- **Timestamp:** {time.strftime('%Y-%m-%d %H:%M:%S')}")
    emit(f"- **Mode:** {mode_label}")
    emit(f"- **Cognitive Log:** `{LOG_PATH}`")
    emit(f"- **Database:** `{db_path.relative_to(ROOT)}`")
    emit("")

    brain = Brain(db_path=str(db_path), llm=llm, log_path=str(ROOT / LOG_PATH))
    try:
        for idx, text in enumerate(prompts, start=1):
            if idx == 3:
                dmn_tick = brain.background.tick()
                emit("## DMN Background Idle Tick (Between Turn 2 and Turn 3)")
                emit(f"- **Tick Result:** `{dmn_tick}`")
                emit(f"- **Affect After Decay:** `{brain.affect.snapshot()}`")
                emit(f"- **Drives After Recovery:** `{brain.drives.snapshot()}`")
                emit("")

            reply = brain.process(text)
            tr = brain.last_trace
            aff = brain.affect.snapshot()
            drv = brain.drives.snapshot()
            mod = tr["modulation"]
            pol = tr["policy"]

            emit(f"## Turn {idx}")
            emit(f"- **User:** {text}")
            emit(f"- **AURA:** {reply.strip()}")
            emit(
                f"- **Affect:** `valence={aff['valence']:+.3f}`, `arousal={aff['arousal']:.3f}`, "
                f"`caution={aff['caution']:.3f}`, `frustration={aff['frustration']:.3f}`, "
                f"`curiosity={aff['curiosity']:.3f}`, `familiarity={aff['familiarity']:.3f}`"
            )
            emit(
                f"- **Neuromodulation:** `DA={mod['dopamine']:.3f}`, `CORT={mod['cortisol']:.3f}`, "
                f"`NE={mod['norepinephrine']:.3f}`, `5HT={mod['serotonin']:.3f}`, "
                f"`temp={mod['temperature']:.3f}`, `require_critic={mod['require_critic']}`"
            )
            emit(
                f"- **Drives:** `energy={drv['energy']:.3f}`, `load={drv['cognitive_load']:.3f}`, "
                f"`curiosity={drv['curiosity']:.3f}`, `rapport={drv['social_rapport']:.3f}`"
            )
            emit(
                f"- **Basal Ganglia:** `policy={pol['policy']}` (`score={pol['score']:.3f}`, "
                f"`last_rpe={pol['last_rpe']:+.4f}`)"
            )
            emit(
                f"- **Thalamus & Critic:** `admitted={tr['thalamic_admitted']}`, "
                f"`suppressed={tr['thalamic_suppressed']}`, "
                f"`critic_ran={tr['inner_monologue'] is not None}`"
            )
            emit(
                f"- **Self-Model:** `turns={brain.self_model.turns}`, "
                f"`uncertainty={brain.self_model.uncertainty:.3f}`, "
                f"`goal={brain.self_model.goal!r}`"
            )
            emit("")

        sleep_report = brain.sleep()
        emit("## Sleep Consolidation (`brain.sleep()`)")
        emit(f"- **Report:** `{sleep_report}`")
        emit(f"- **Drives After Rest:** `{brain.drives.snapshot()}`")
        emit(f"- **Self-Narrative:** {brain.self_model.self_narrative}")
        emit(f"- **Basal Ganglia Q-values:** `{brain.basal_ganglia.snapshot()['q_values']}`")
        emit("- **Neocortex Semantic Facts:**")
        for fact in brain.neocortex.list_facts(limit=10):
            emit(
                f"  - `[{fact['category']}:{fact['subject']}]` (conf={fact['confidence']:.2f}, "
                f"reinf={fact['reinforcement_count']}): {fact['fact']}"
            )
        emit("")
    finally:
        brain.shutdown()

    # Cold restart persistence & recall verification
    restarted = Brain(db_path=str(db_path), llm=llm, log_path=str(ROOT / LOG_PATH))
    try:
        recall_query = "How do we fix a retry helper production crash safely?"
        q_vec = restarted.llm.embed(recall_query)
        ep_hits = restarted.memory.retrieve(
            recall_query, limit=3, query_embedding=q_vec, affect=restarted.affect.snapshot()
        )
        neo_hits = restarted.neocortex.retrieve(recall_query, limit=3, query_embedding=q_vec)

        emit("## Cold Restart Recall Verification")
        emit(f"- **Restored Turns:** `{restarted.self_model.turns}` | **Energy:** `{restarted.drives.state.energy:.3f}`")
        if ep_hits:
            emit(f"- **Hippocampus Top Hit:** `id={ep_hits[0]['id']}`, `score={ep_hits[0]['score']}` — {ep_hits[0]['user']}")
        if neo_hits:
            emit(f"- **Neocortex Top Hit:** `score={neo_hits[0]['score']}` — {neo_hits[0]['fact']}")
        emit("")
    finally:
        restarted.shutdown()

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved readable report to: {report_path}")
    print(f"Saved structured cognitive log to: {ROOT / LOG_PATH}")
    return report_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AURA multi-turn brain architecture experiment.")
    parser.add_argument("--offline", action="store_true", help="Force offline stub instead of Ollama.")
    parser.add_argument("--keep-db", action="store_true", help="Keep previous experiment.sqlite3 state.")
    args = parser.parse_args()
    run_experiment(force_offline=args.offline, keep_db=args.keep_db)

