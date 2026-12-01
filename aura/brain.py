from typing import Any, Optional

from aura.affect.drives import Homeostasis
from aura.affect.emotion_engine import EmotionEngine
from aura.affect.feelings import FeelingEngine
from aura.cognition.basal_ganglia import BasalGanglia
from aura.cognition.executive import Executive
from aura.cognition.global_workspace import GlobalWorkspace
from aura.cognition.self_model import SelfModel
from aura.cognition.thalamus import Thalamus
from aura.config import DB_PATH, LOG_PATH
from aura.llm.language_model import LanguageModel
from aura.logger import close_logger, get_logger
from aura.memory.hippocampus import Hippocampus
from aura.memory.neocortex import Neocortex
from aura.storage.db import BrainDatabase
from aura.unconscious.consolidation import SleepConsolidator
from aura.unconscious.subconscious import Subconscious


class Brain:
    """Unified brain-inspired cognitive orchestrator integrating all AURA subsystems."""

    def __init__(
        self,
        db_path: str = DB_PATH,
        llm: Optional[LanguageModel] = None,
        log_path: Optional[str] = LOG_PATH,
    ):
        self.log = get_logger("aura.brain", log_path=log_path)
        self.db = BrainDatabase(db_path)
        self.llm = llm or LanguageModel()
        self.memory = Hippocampus(self.db)
        self.neocortex = Neocortex(self.db)
        self.affect = EmotionEngine(self.db)
        self.drives = Homeostasis(self.db)
        self.feelings = FeelingEngine(self.db)
        self.thalamus = Thalamus()
        self.self_model = SelfModel(self.db)
        self.basal_ganglia = BasalGanglia(self.db)
        self.executive = Executive()
        self.workspace = GlobalWorkspace()
        self.consolidator = SleepConsolidator(
            self.memory, self.neocortex, self.self_model, feelings=self.feelings
        )
        self.background = Subconscious(
            db=self.db,
            affect=self.affect,
            drives=self.drives,
            hippocampus=self.memory,
            consolidator=self.consolidator,
            llm=self.llm,
            log=self.log,
            feelings=self.feelings,
        )
        self.history: list[dict[str, str]] = []
        self.last_trace: dict[str, Any] = {}
        self.log.info("Brain initialized (db=%s, model=%s)", db_path, self.llm.model)

    def start_background(self) -> None:
        self.background.start()
        self.log.info("DMN background thread started")

    def sleep(self) -> dict[str, Any]:
        """Trigger episodic-to-semantic sleep consolidation and homeostatic recovery."""
        report = self.consolidator.consolidate(llm=self.llm)
        self.drives.rest()
        self.basal_ganglia.reset_traces()
        self.log.info("Sleep consolidation | report=%s | narrative=%s", report, self.self_model.self_narrative)
        return report

    def shutdown(self) -> None:
        self.background.stop()
        self.db.close()
        self.log.info("Brain shutdown complete")
        close_logger(self.log)

    def process(self, text: str) -> str:
        self.background.record_activity()
        query_vec = self.llm.embed(text)
        pre_mod = self.affect.modulate(self.drives.state)

        # 1. Hippocampal (episodic) & Neocortical (semantic) retrieval
        memories = self.memory.retrieve(
            text,
            limit=pre_mod.retrieval_limit,
            query_embedding=query_vec,
            affect=self.affect.snapshot(),
        )
        facts = self.neocortex.retrieve(text, limit=4, query_embedding=query_vec)

        # 2. Limbic appraisal, RPE learning, homeostatic drives & neuromodulation
        appraisal = self.affect.appraise(text, memories, llm=self.llm)
        self.basal_ganglia.learn_from_outcome(appraisal)
        drives_snap = self.drives.update(text, appraisal, len(memories))
        modulation = self.affect.modulate(self.drives.state).to_dict()

        # 3. Subconscious feedback tracking, Self-Model & Feeling synthesis
        bg = self.background.update(text, appraisal)
        focus_goal = self.executive.infer_goal(text, self.self_model.goal)
        sm = self.self_model.update(
            appraisal,
            memory_count=len(memories),
            fact_count=len(facts),
            focus_goal=focus_goal,
        )
        feelings_snap = self.feelings.update(
            text=text,
            appraisal=appraisal,
            affect=self.affect.state,
            drives=self.drives.state,
            memories=memories,
            facts=facts,
            uncertainty=sm["uncertainty"],
            query_embedding=query_vec,
            rpe=self.basal_ganglia.last_rpe,
        )

        # 4. Basal Ganglia action-policy selection
        policy = self.basal_ganglia.select_policy(
            text, appraisal["affect"], drives_snap, sm["uncertainty"]
        )

        # 5. Thalamus salience gating -> Global Workspace broadcast
        dmn_thoughts = self.background.pending_thoughts(limit=3, consume=True)
        gated = self.thalamus.gate(
            memories=memories,
            facts=facts,
            background_thoughts=dmn_thoughts,
            appraisal=appraisal,
            drives=drives_snap,
            salience_threshold=modulation["salience_threshold"],
        )
        shared = self.workspace.broadcast(
            user_text=text,
            memories=gated,
            appraisal=appraisal,
            background=bg,
            self_model=sm,
            modulation=modulation,
            drives=drives_snap,
            policy=policy,
            feelings=feelings_snap,
        )

        # 6. Prefrontal Executive inner monologue / inhibition critic
        inner_monologue = self.executive.deliberate(shared, modulation, policy, llm=self.llm)

        # 7. Language Cortex response generation
        self.history.append({"role": "user", "content": text})
        try:
            answer = self.llm.generate(
                shared,
                self.history,
                modulation=modulation,
                policy=policy,
                inner_monologue=inner_monologue,
            )
        except Exception:
            self.history.pop()
            raise
        self.history.append({"role": "assistant", "content": answer})

        # 8. Hippocampal episodic encoding
        episode_vec = self.llm.embed(f"{text}\n{answer[:200]}")
        self.memory.store(
            text,
            answer,
            appraisal,
            appraisal["importance"],
            embedding=episode_vec,
        )

        self.last_trace = {
            "policy": policy,
            "modulation": modulation,
            "feelings": {
                "primary": feelings_snap["primary"],
                "secondary": feelings_snap["secondary"],
                "mixed": feelings_snap["mixed"],
                "active_feelings": feelings_snap["active_feelings"],
            },
            "thalamic_admitted": len(gated["admitted"]),
            "thalamic_suppressed": gated["suppressed_count"],
            "inner_monologue": inner_monologue,
        }
        top_feel = ", ".join(
            f"{item['name']}={item['intensity']:.2f}" for item in feelings_snap["active_feelings"][:3]
        )
        self.log.info(
            "Turn=%d | policy=%s (rpe=%+.3f) | affect=%s | feelings=[%s] | "
            "neuro(DA=%.2f,CORT=%.2f,NE=%.2f,temp=%.2f) | gate(admitted=%d,suppressed=%d) | critic=%s | input=%r",
            sm["turns"],
            policy["policy"],
            policy["last_rpe"],
            appraisal["affect"],
            top_feel,
            modulation["dopamine"],
            modulation["cortisol"],
            modulation["norepinephrine"],
            modulation["temperature"],
            len(gated["admitted"]),
            gated["suppressed_count"],
            inner_monologue["mode"] if inner_monologue else "none",
            text[:80],
        )
        return answer
