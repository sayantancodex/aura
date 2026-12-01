import tempfile
import unittest
from pathlib import Path
from typing import Any, Optional

from aura.affect.feelings import FEELING_TAXONOMY, TOTAL_TAXONOMY_ENTRIES
from aura.brain import Brain
from aura.llm.language_model import LanguageModel


class FakeLanguageModel(LanguageModel):
    """Deterministic local fake for testing all cognitive subsystems without Ollama."""

    def __init__(self):
        super().__init__(model="fake", embed_model="fake-embed", url="http://localhost:11434")
        self.calls: list[dict[str, Any]] = []
        self._embed_available = False  # Force pure-Python local hash vectors.

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        timeout: int = 30,
    ) -> Optional[dict[str, Any]]:
        if "Prefrontal Executive" in system_prompt:
            return {
                "plan": "Verify facts from workspace and answer cautiously.",
                "risks_or_gaps": "Check prior error context.",
                "inhibition_check": "Do not overclaim.",
            }
        if "sleep consolidation" in system_prompt:
            return {
                "facts": [
                    {
                        "category": "user_fact",
                        "subject": "architecture",
                        "fact": "User is building a local brain-inspired cognitive architecture in AURA.",
                        "confidence": 0.85,
                        "source_id": 1,
                    }
                ],
                "self_reflection": "Building modular local cognitive architecture with persistent memory.",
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
        self.calls.append(
            {
                "workspace": workspace,
                "modulation": modulation,
                "policy": policy,
                "inner_monologue": inner_monologue,
            }
        )
        return f"Ack ({(policy or {}).get('policy', 'direct_answer')}): {workspace['input']}"


class BrainArchitectureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmpdir.name) / "aura_test.sqlite3")
        self.log_path = str(Path(self.tmpdir.name) / "aura_test.log")
        self.llm = FakeLanguageModel()
        self.brain = Brain(db_path=self.db_path, llm=self.llm, log_path=self.log_path)

    def tearDown(self) -> None:
        self.brain.shutdown()
        self.tmpdir.cleanup()

    def test_full_cognitive_pipeline_and_persistence(self) -> None:
        # Short social greeting should select natural conversational policy, not clarify_first.
        self.brain.process("hey how are you")
        self.assertIn(
            self.brain.last_trace["policy"]["policy"],
            ("direct_answer", "exploratory_dialogue"),
        )

        reply1 = self.brain.process("Help me design a brain architecture for AURA memory!")
        self.assertIn("Ack", reply1)
        self.assertEqual(self.brain.self_model.turns, 2)
        self.assertEqual(len(self.brain.memory.recent(5)), 2)

        # Negative/error feedback should elevate caution and trigger prefrontal critic + verify policy.
        reply2 = self.brain.process("That failed with a broken error, please check why it crashed!")
        self.assertIn("Ack", reply2)
        self.assertGreater(self.brain.affect.state.caution, 0.2)
        self.assertIsNotNone(self.brain.last_trace["inner_monologue"])
        self.assertIn(
            self.brain.last_trace["policy"]["policy"],
            ("verify_and_correct", "deep_deliberate"),
        )

        # Positive follow-up should trigger RPE reward learning on the previous policy.
        self.brain.process("Thanks, that was super helpful and worked great!")
        self.assertNotEqual(self.brain.basal_ganglia.last_rpe, 0.0)

        # Persistence across Brain restarts (SQLite state).
        self.brain.shutdown()
        self.assertTrue(Path(self.log_path).exists())
        self.assertIn("Brain initialized", Path(self.log_path).read_text(encoding="utf-8"))
        reloaded = Brain(db_path=self.db_path, llm=FakeLanguageModel(), log_path=self.log_path)
        try:
            self.assertEqual(reloaded.self_model.turns, 4)
            self.assertGreater(len(reloaded.memory.recent(5)), 0)
            recalled = reloaded.memory.retrieve(
                "brain architecture memory",
                query_embedding=reloaded.llm.embed("brain architecture memory"),
            )
            self.assertGreaterEqual(len(recalled), 1)
        finally:
            reloaded.shutdown()

    def test_dmn_background_tick_and_sleep_consolidation(self) -> None:
        self.brain.process("I want to build a local hippocampal and neocortical memory system.")
        self.brain.process("Thanks, that memory design explanation was great!")

        # DMN tick should enqueue a spontaneous replay thought and gently recover drives.
        tick_info = self.brain.background.tick()
        self.assertTrue(tick_info["replayed"])
        thoughts = self.brain.background.pending_thoughts(limit=5, consume=False)
        self.assertGreaterEqual(len(thoughts), 1)

        # Next process() consumes pending DMN thoughts through Thalamus -> GlobalWorkspace.
        self.brain.process("What did we just discuss about memory?")
        admitted_sources = {
            item["source"] for item in self.llm.calls[-1]["workspace"]["conscious_contents"]
        }
        self.assertIn("default_mode_network", admitted_sources)

        # Sleep consolidation distills unconsolidated episodes into Neocortex semantic facts.
        sleep_report = self.brain.sleep()
        self.assertGreaterEqual(sleep_report["consolidated_episodes"], 1)
        self.assertGreaterEqual(sleep_report["facts_added"], 1)
        facts = self.brain.neocortex.list_facts()
        self.assertGreaterEqual(len(facts), 1)
        self.assertEqual(self.brain.drives.state.energy, 1.0)

    def test_thalamus_neocortex_modulation_and_dmn_thread(self) -> None:
        # Neocortex deduplicates/reinforces identical or near-identical facts.
        emb = self.llm.embed("User prefers local Ollama models.")
        id1 = self.brain.neocortex.upsert_fact(
            "preference", "llm", "User prefers local Ollama models.", confidence=0.6, embedding=emb
        )
        id2 = self.brain.neocortex.upsert_fact(
            "preference", "llm", "User prefers local Ollama models.", confidence=0.6, embedding=emb
        )
        self.assertEqual(id1, id2)
        facts = self.brain.neocortex.list_facts()
        self.assertEqual(facts[0]["reinforcement_count"], 2)

        # Thalamus filters low-salience items and caps admitted count.
        gated = self.brain.thalamus.gate(
            memories=[{"id": i, "score": 0.1 * i, "user": f"m{i}", "assistant": "a"} for i in range(1, 8)],
            facts=[],
            background_thoughts=[],
            appraisal={"importance": 0.2},
            drives={"energy": 0.2, "cognitive_load": 0.8, "curiosity": 0.9},
            salience_threshold=0.35,
            max_items=3,
        )
        self.assertLessEqual(len(gated["admitted"]), 3)
        self.assertGreater(gated["suppressed_count"], 0)

        # High caution lowers sampling temperature and enables critic.
        self.brain.affect.state.caution = 0.8
        self.brain.affect.state.frustration = 0.6
        high_caution_mod = self.brain.affect.modulate(self.brain.drives.state)
        self.assertTrue(high_caution_mod.require_critic)
        self.assertLess(high_caution_mod.temperature, 0.55)

        # Background DMN thread starts and stops cleanly.
        self.brain.background.start(interval=0.5)
        self.brain.background.stop()

    def test_interpersonal_negativity_and_negated_praise(self) -> None:
        # Hostile interpersonal phrase must shift valence negative and raise caution/cortisol.
        self.brain.process("i actually hate you")
        self.assertLess(self.brain.affect.state.valence, -0.1)
        self.assertGreater(self.brain.affect.state.caution, 0.15)
        self.assertGreater(self.brain.affect.state.frustration, 0.1)

        # Negated praise ("not at all perfect ... worst") must register as negative, not positive.
        prev_val = self.brain.affect.state.valence
        self.brain.process("bro you are not at all perfect you the worst cant do even a single task")
        self.assertLess(self.brain.affect.state.valence, prev_val)
        self.assertGreater(self.brain.affect.state.caution, 0.35)
        self.assertEqual(self.brain.background.counts["positive_feedback"], 0)
        self.assertGreaterEqual(self.brain.background.counts["negative_feedback"], 2)

    def test_feeling_taxonomy_mixed_and_memory_feelings(self) -> None:
        self.assertEqual(len(FEELING_TAXONOMY), 14)
        self.assertEqual(TOTAL_TAXONOMY_ENTRIES, 280)

        # Mixed positive + negative cues should trigger complex/mixed feelings.
        self.brain.process("Thanks for the help, though this crash is still frustrating and scary.")
        snap = self.brain.feelings.snapshot()
        active_names = {f["name"] for f in snap["active_feelings"]}
        self.assertTrue(snap["mixed"])
        self.assertIn("Ambivalence", active_names)

        # Resolving a remembered crash triggers Relief / Closure and memory resonance feelings.
        self.brain.process("Awesome, fixing the crash worked and everything is clear now!")
        resolved = self.brain.feelings.snapshot(top_n=10)
        resolved_names = {f["name"] for f in resolved["active_feelings"]}
        self.assertTrue({"Relief", "Closure"} & resolved_names)
        self.assertIn("feelings", self.llm.calls[-1]["workspace"])

        # Feelings persist across Brain restarts.
        self.brain.shutdown()
        reloaded = Brain(db_path=self.db_path, llm=FakeLanguageModel(), log_path=self.log_path)
        try:
            self.assertEqual(reloaded.feelings.snapshot()["primary"], resolved["primary"])
        finally:
            reloaded.shutdown()

    def test_recurrent_feeling_net_learning_and_sleep_plasticity(self) -> None:
        net = self.brain.feelings.net
        self.assertEqual(net.snapshot()["architecture"], "46->24(RNN)->14")
        initial_steps = net.train_steps

        # Direct gradient descent step decreases BCE loss on a fixed target vector.
        x = [0.25] * 46
        y = [0.9 if i == 0 else 0.05 for i in range(14)]
        first_loss = net.train_step(x, y, lr=0.1)
        for _ in range(10):
            later_loss = net.train_step(x, y, lr=0.1)
        self.assertLess(later_loss, first_loss)

        # Processing turns updates recurrent hidden mood vector h and buffers replay experiences.
        self.brain.process("I am so excited and grateful to build this brain architecture!")
        self.brain.process("Wait, that crashed with an awful error!")
        snap_before_sleep = self.brain.feelings.snapshot()
        self.assertGreater(snap_before_sleep["neural"]["latent_norm"], 0.0)
        self.assertGreaterEqual(snap_before_sleep["neural"]["replay_buffer_size"], 2)

        # Sleep consolidation trains RecurrentFeelingNet on buffered replay trajectories.
        sleep_report = self.brain.sleep()
        self.assertIn("neural_training", sleep_report)
        self.assertGreater(sleep_report["neural_training"]["steps"], 0)
        self.assertGreater(self.brain.feelings.net.train_steps, initial_steps + 11)

        # Neural weights and recurrent mood vector persist across restarts.
        saved_h = list(self.brain.feelings.net.h)
        saved_steps = self.brain.feelings.net.train_steps
        self.brain.shutdown()
        reloaded = Brain(db_path=self.db_path, llm=FakeLanguageModel(), log_path=self.log_path)
        try:
            self.assertEqual(reloaded.feelings.net.train_steps, saved_steps)
            for a, b in zip(reloaded.feelings.net.h, saved_h):
                self.assertAlmostEqual(a, b, places=5)
        finally:
            reloaded.shutdown()

    def test_basal_ganglia_td_lambda_eligibility_traces(self) -> None:
        bg = self.brain.basal_ganglia
        # Turn 1: deep deliberation on a complex technical problem (caution=0.0, long prompt)
        p1 = bg.select_policy(
            "Please carefully analyze why our distributed queue backpressure drops messages under burst load.",
            {"valence": 0.0, "arousal": 0.65, "caution": 0.0, "frustration": 0.0},
            {"curiosity": 0.5},
            uncertainty=0.35,
        )["policy"]
        self.assertEqual(p1, "deep_deliberate")

        # Turn 2: neutral clarification/follow-up switches last_policy to direct_answer
        p2 = bg.select_policy(
            "Check node logs",
            {"valence": 0.0, "arousal": 0.1, "caution": 0.0, "frustration": 0.0},
            {"curiosity": 0.45},
            uncertainty=0.2,
        )["policy"]
        self.assertEqual(p2, "direct_answer")
        self.assertAlmostEqual(bg.eligibility["deep_deliberate"], 0.7, places=4)
        self.assertAlmostEqual(bg.eligibility["direct_answer"], 1.0, places=4)

        # Turn 3: delayed positive resolution credits both recent direct_answer and earlier deep_deliberate
        rpe = bg.learn_from_outcome({"outcome_appraisal": 0.9})
        self.assertGreater(rpe, 0.0)
        self.assertGreater(bg.q_values["direct_answer"], 0.5)
        self.assertGreater(bg.q_values["deep_deliberate"], 0.5)
        self.assertGreater(bg.q_values["direct_answer"], bg.q_values["deep_deliberate"])

        # Sleep clears eligibility traces while preserving learned Q-values.
        saved_q = bg.q_values["deep_deliberate"]
        self.brain.sleep()
        self.assertEqual(bg.eligibility["deep_deliberate"], 0.0)
        self.assertEqual(bg.q_values["deep_deliberate"], saved_q)


if __name__ == "__main__":
    unittest.main()
