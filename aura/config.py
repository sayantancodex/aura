import os
from dotenv import load_dotenv

load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OLLAMA_THINK = os.getenv("AURA_OLLAMA_THINK", "false").lower() in ("1", "true", "yes")
DB_PATH = os.getenv("AURA_DB", "data/aura.sqlite3")
LOG_PATH = os.getenv("AURA_LOG_PATH", "logs/aura.log")
MONITOR_HOST = os.getenv("AURA_MONITOR_HOST", "127.0.0.1")
MONITOR_PORT = int(os.getenv("AURA_MONITOR_PORT", "8765"))

IMPORTANCE_THRESHOLD = float(os.getenv("AURA_IMPORTANCE_THRESHOLD", "0.55"))
EMOTION_DECAY = float(os.getenv("AURA_EMOTION_DECAY", "0.88"))

# Cognitive architecture controls
MAX_WORKSPACE_ITEMS = int(os.getenv("AURA_MAX_WORKSPACE_ITEMS", "6"))
SALIENCE_THRESHOLD = float(os.getenv("AURA_SALIENCE_THRESHOLD", "0.25"))
ENABLE_LLM_APPRAISAL = os.getenv("AURA_LLM_APPRAISAL", "false").lower() in ("1", "true", "yes")
ENABLE_INNER_MONOLOGUE = os.getenv("AURA_INNER_MONOLOGUE", "true").lower() in ("1", "true", "yes")
DMN_TICK_SECONDS = float(os.getenv("AURA_DMN_TICK_SECONDS", "15.0"))
SLEEP_IDLE_SECONDS = float(os.getenv("AURA_SLEEP_IDLE_SECONDS", "120.0"))
