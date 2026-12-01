# AURA — Artificial Unified Reasoning Architecture

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](requirements.txt)

**AURA** is a local-first, brain-inspired cognitive architecture built around local [Ollama](https://ollama.com/) inference (`qwen3.5:4b`) and thread-safe SQLite Write-Ahead Logging (WAL) persistence. Rather than treating each LLM turn as a stateless completion over a sliding window, AURA coordinates functional computational analogs of eleven interacting neural subsystems to regulate decoding parameters, synthesize persistent mood dynamics, consolidate episodic memories into semantic knowledge, learn conversational policies via $\text{TD}(\lambda)$ eligibility traces, and visualize internal telemetry in real time.

> **Research Scope Note:** AURA models affective, homeostatic, and self-referential variables strictly as functional computational control signals and does not claim phenomenal consciousness or subjective sentience.

---

## Implemented Neural Subsystems

| Subsystem | Module | Responsibility |
| --- | --- | --- |
| **Limbic System** | `aura/affect/emotion_engine.py` | Negation-aware appraisal (4-token backward window), exponential decay, and causal neuromodulator control (`dopamine`, `cortisol`, `norepinephrine`, `serotonin`) governing decoding temperature, `top_p`, token budget, retrieval depth, salience thresholds, and critic gating. |
| **Feeling Synthesis & RNN** | `aura/affect/feelings.py`, `feeling_net.py` | Neuro-symbolic fusion across 14 categories / 280 feelings paired with `RecurrentFeelingNet` (`46 -> 24 -> 14`, 2,054 parameters) maintaining persistent latent mood inertia trained via sleep-replay backpropagation. |
| **Homeostatic Drives** | `aura/affect/drives.py` | Tracks cognitive `energy`, `curiosity`, `social_rapport`, and `cognitive_load` across turns, idle DMN ticks, and sleep recovery. |
| **Hippocampus & Neocortex** | `aura/memory/` | Hybrid episodic retrieval (multi-granular `blake2b` 256-dim / Ollama embeddings + lexical overlap + exponential recency + mood-congruent recall + reconsolidation) paired with deduplicated long-term semantic facts ($\cos \ge 0.90$ merge). |
| **Thalamus & Global Workspace** | `aura/cognition/thalamus.py`, `global_workspace.py` | Salience-gated attention bottleneck ($K \le 6$) regulating broadcast into working memory. |
| **Basal Ganglia** | `aura/cognition/basal_ganglia.py` | Discrete 5-policy action selection (`direct_answer`, `deep_deliberate`, `clarify_first`, `verify_and_correct`, `exploratory_dialogue`) trained with replacing $\text{TD}(\lambda)$ eligibility traces ($\lambda=0.7$, $\alpha=0.2$, episode/sleep boundary reset). |
| **Prefrontal Executive & Self-Model** | `aura/cognition/executive.py`, `self_model.py` | Goal inference, two-stage private inner-critic verification under high caution/cortisol, persistent epistemic uncertainty calibration, and autobiographical narrative. |
| **Default Mode Network & Sleep** | `aura/unconscious/` | Asynchronous 15s background daemon for affect decay, associative memory replay thoughts, and offline episodic-to-semantic sleep consolidation + RNN plasticity. |
| **Persistence & Live Telemetry** | `aura/storage/db.py`, `monitor.py` | Thread-safe SQLite WAL database (`data/aura.sqlite3`), structured cycle logs (`logs/aura.log`), and an interactive local browser dashboard (`http://127.0.0.1:8765`). |

---

## Setup (Windows PowerShell / Cross-Platform)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python main.py
```

### Default Local Configuration
- **Chat model:** `qwen3.5:4b` (via Ollama at `http://localhost:11434`, `AURA_OLLAMA_THINK=false`)
- **Embeddings:** Ollama `/api/embed` (`nomic-embed-text` when available) with deterministic 256-dim multi-granular `blake2b` fallback (unigrams, 4/5-char stems, bigrams, character 3/4-grams)
- **Interactive CLI commands:** `/state`, `/drives`, `/memories`, `/facts`, `/thoughts`, `/sleep`, `/quit`

---

## Reproducing Tests, Benchmarks & Live Monitor

```powershell
# 1. Automated unit & integration suite (8 tests, offline deterministic)
python -m unittest discover -s tests -v

# 2. Full quantitative benchmark suite (offline ablations)
python experiments/run_jair_benchmark.py

# 3. Full suite including live Ollama qwen3.5:4b comparison
python experiments/run_jair_benchmark.py --live-llm

# 4. Scripted multi-turn + DMN + sleep lifecycle experiment
python -u experiments/run_experiment.py

# 5. Live browser neural topology & telemetry monitor
python monitor.py --db logs/experiment.sqlite3
```

### Verified Benchmark Summary
Executed locally on Windows (Python 3.10, `qwen3.5:4b` CPU inference for live runs; outputs saved to `logs/jair_benchmark_results.json`):
- **Unit & Integration Suite (`tests/`):** `8/8` passing in `2.058s`.
- **14-Category Affective & Negation Suite (`N=56` + `N=28` OOD slice):** `75.0%` Top-1, `96.4%` Top-3, `100.0%` negation accuracy, `57.1%` Mixed F1 (vs. `1.8%` random RNN, `19.6%` pure RNN, `73.2%` rule-only); generalizes to `78.6%` Top-1 (`89.3%` Top-3) on the unseen `28`-utterance empathetic slice.
- **Complementary Memory & Morphological Retrieval (`30` episodes / `12` queries):** `100.0%` cold-restart Recall@1 (`0.0%` sliding window baseline, `3.0x` episodic-to-semantic compression); 256-dim multi-granular `blake2b` vectors achieve `1.000` MRR (`100.0%` R@1) on inflected queries vs. `0.787` MRR for 64-dim unigram/trigram hashes and `0.833` MRR for lexical matching alone.
- **Causal Neuromodulation (`36` prompts across 3 regimes):** `100.0%` policy separation; `0.0%` critic activation on casual greetings (`T = 0.690`) vs. `100.0%` critic activation on technical crashes (`T = 0.566`) and interpersonal hostility (`T = 0.555`).
- **Delayed Policy Credit Assignment ($\text{TD}(0)$ vs. $\text{TD}(\lambda=0.7)$):** `+0.2962` distal Q-value separation (`0.5606` helpful vs. `0.2644` harmful) across delayed 3-turn episodes vs. `0.0000` under $\text{TD}(0)$.
- **Live `qwen3.5:4b` Comparison:** Full AURA achieves `100.0%` cautious abstention on unverified crash probes (`50.0%` Vanilla) and `100.0%` cross-session cold-restart recall (`0.0%` Vanilla) while maintaining `100.0%` natural greetings.

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Sayantan Patra.
