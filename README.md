# AURA — Artificial Unified Reasoning Architecture

A local brain-inspired cognitive architecture around Ollama. Research prototype only; it implements functional analogs of human brain subsystems without claiming literal consciousness or subjective feelings.

## Setup (Windows PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python main.py
```
Default chat model: `qwen3.5:4b`; embedding model: `nomic-embed-text` (with offline hash-vector fallback); Ollama URL: `http://localhost:11434`.

## Implemented Brain Subsystems
- **Limbic System & Homeostasis** (`aura/affect/`): Affect appraisal, neuromodulators (dopamine, cortisol, norepinephrine, serotonin) that causally control LLM sampling & critic gating, and persistent homeostatic drives (`energy`, `curiosity`, `social_rapport`, `cognitive_load`).
- **Hippocampus & Neocortex** (`aura/memory/`): Vector + lexical + recency + mood-congruent episodic recall with reconsolidation, paired with long-term semantic fact storage.
- **Thalamus & Global Workspace** (`aura/cognition/thalamus.py`, `global_workspace.py`): Salience filtering and capacity-limited conscious broadcast.
- **Basal Ganglia, Prefrontal Executive & Self-Model** (`aura/cognition/`): Reward-prediction-error (RPE) policy learning, private inner-monologue/inhibition critic, and persistent autobiographical self-model.
- **Default Mode Network & Sleep Consolidation** (`aura/unconscious/`): Asynchronous background tick loop for affect decay, memory replay thoughts, and episodic-to-semantic sleep consolidation.
- **Local Database & Logs**: `data/aura.sqlite3` (SQLite WAL) and `logs/aura.log` (structured cognitive cycle log).

## Run Experiment, Live GUI Monitor & Tests
```powershell
python -u experiments/run_experiment.py
python monitor.py --db logs/experiment.sqlite3
python -m unittest discover -s tests -v
```
- `monitor.py` launches the local live brain visualization GUI at `http://127.0.0.1:8765` (watching SQLite + `logs/aura.log` in real time, with interactive chat, DMN tick, and sleep triggers).
- Experiment outputs are written to `logs/experiment_report.md` and logged to `logs/aura.log`.

## Interactive Commands
`/state`, `/drives`, `/memories`, `/facts`, `/thoughts`, `/sleep`, `/quit`
