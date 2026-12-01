import json
import sqlite3
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

from aura.affect.drives import DriveState
from aura.affect.emotion_engine import AffectState, EmotionEngine
from aura.brain import Brain
from aura.config import DB_PATH, LOG_PATH, MONITOR_HOST, MONITOR_PORT

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DASHBOARD_PATH = Path(__file__).resolve().parent / "dashboard.html"


def _resolve_safe_db(raw_path: Optional[str]) -> Path:
    """Restrict monitor DB access to .sqlite3 files under data/ or logs/."""
    default_path = (ROOT_DIR / DB_PATH).resolve()
    if not raw_path:
        return default_path
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = ROOT_DIR / candidate
    resolved = candidate.resolve()
    allowed_roots = ((ROOT_DIR / "data").resolve(), (ROOT_DIR / "logs").resolve())
    if resolved.suffix == ".sqlite3" and any(
        root == resolved.parent or root in resolved.parents for root in allowed_roots
    ):
        return resolved
    return default_path


def _list_available_dbs() -> list[str]:
    found: list[str] = []
    for folder in ("data", "logs"):
        dir_path = ROOT_DIR / folder
        if dir_path.exists():
            for p in sorted(dir_path.glob("*.sqlite3")):
                found.append(p.relative_to(ROOT_DIR).as_posix())
    if DB_PATH not in found:
        found.insert(0, DB_PATH)
    return found


def _read_json_kv(conn: sqlite3.Connection, key: str, default: Any) -> Any:
    row = conn.execute("SELECT value FROM kv_state WHERE key = ?", (key,)).fetchone()
    if not row:
        return default
    try:
        return json.loads(row[0])
    except json.JSONDecodeError:
        return default


def read_snapshot_from_disk(db_path: Path, log_path: Path) -> dict[str, Any]:
    """Read live AURA cognitive state from SQLite + tail of aura.log safely."""
    affect = {
        "valence": 0.0,
        "arousal": 0.1,
        "caution": 0.0,
        "familiarity": 0.0,
        "curiosity": 0.3,
        "frustration": 0.0,
    }
    drives = {
        "energy": 1.0,
        "curiosity": 0.45,
        "social_rapport": 0.5,
        "cognitive_load": 0.1,
    }
    self_model = {
        "turns": 0,
        "goal": "help with the current request",
        "active_goals": ["help with the current request"],
        "core_traits": ["curious", "memory-grounded", "cautious-under-uncertainty"],
        "uncertainty": 0.5,
        "last_outcome": "none",
        "self_narrative": "No consolidated narrative yet.",
    }
    basal_ganglia = {
        "q_values": {
            "direct_answer": 0.5,
            "deep_deliberate": 0.5,
            "clarify_first": 0.5,
            "verify_and_correct": 0.5,
            "exploratory_dialogue": 0.5,
        },
        "last_policy": None,
        "last_rpe": 0.0,
    }
    subconscious = {"positive_feedback": 0, "negative_feedback": 0, "turns": 0}
    feelings = {
        "primary": "Calmness",
        "secondary": "Curiosity",
        "mixed": False,
        "active_feelings": [
            {"name": "Calmness", "intensity": 0.30, "categories": ["Calm & peacefulness"]},
            {"name": "Curiosity", "intensity": 0.35, "categories": ["Surprise & curiosity"]},
        ],
        "active_categories": ["Calm & peacefulness", "Surprise & curiosity"],
        "taxonomy_categories": 14,
        "taxonomy_entries": 280,
    }
    episodes: list[dict[str, Any]] = []
    facts: list[dict[str, Any]] = []
    thoughts: list[dict[str, Any]] = []

    if db_path.exists():
        conn = sqlite3.connect(str(db_path), timeout=2.0)
        conn.row_factory = sqlite3.Row
        try:
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "kv_state" in tables:
                affect = _read_json_kv(conn, "affect", affect)
                drives = _read_json_kv(conn, "drives", drives)
                self_model = _read_json_kv(conn, "self_model", self_model)
                basal_ganglia = _read_json_kv(conn, "basal_ganglia", basal_ganglia)
                subconscious = _read_json_kv(conn, "subconscious", subconscious)
                feelings = _read_json_kv(conn, "feelings", feelings)
            if "episodes" in tables:
                episodes = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT id, ts, user_text, assistant_text, importance,
                               valence, arousal, recall_count, consolidated
                        FROM episodes
                        ORDER BY ts DESC
                        LIMIT 12
                        """
                    ).fetchall()
                ]
            if "semantic_facts" in tables:
                facts = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT id, ts, category, subject, fact, confidence, reinforcement_count
                        FROM semantic_facts
                        ORDER BY confidence DESC, ts DESC
                        LIMIT 15
                        """
                    ).fetchall()
                ]
            if "thought_queue" in tables:
                thoughts = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT id, ts, kind, content, salience, consumed
                        FROM thought_queue
                        ORDER BY ts DESC
                        LIMIT 15
                        """
                    ).fetchall()
                ]
        finally:
            conn.close()

    # Compute causal neuromodulators from the persisted affect + drive state.
    temp_engine = EmotionEngine(db=None)
    temp_engine.state = AffectState(
        valence=float(affect.get("valence", 0.0)),
        arousal=float(affect.get("arousal", 0.1)),
        caution=float(affect.get("caution", 0.0)),
        familiarity=float(affect.get("familiarity", 0.0)),
        curiosity=float(affect.get("curiosity", 0.3)),
        frustration=float(affect.get("frustration", 0.0)),
    )
    drive_obj = DriveState(
        energy=float(drives.get("energy", 1.0)),
        curiosity=float(drives.get("curiosity", 0.45)),
        social_rapport=float(drives.get("social_rapport", 0.5)),
        cognitive_load=float(drives.get("cognitive_load", 0.1)),
    )
    modulation = temp_engine.modulate(drive_obj).to_dict()

    log_lines: list[str] = []
    if log_path.exists():
        raw_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        log_lines = raw_lines[-60:]

    return {
        "db_path": db_path.relative_to(ROOT_DIR).as_posix()
        if ROOT_DIR in db_path.parents
        else str(db_path),
        "db_exists": db_path.exists(),
        "available_dbs": _list_available_dbs(),
        "affect": affect,
        "feelings": feelings,
        "drives": drives,
        "neuromodulation": modulation,
        "self_model": self_model,
        "basal_ganglia": basal_ganglia,
        "subconscious": subconscious,
        "episodes": episodes,
        "facts": facts,
        "thoughts": thoughts,
        "log_lines": log_lines,
    }


class MonitorRuntime:
    """Thread-safe controller bridging read-only DB/log inspection and interactive Brain calls."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        log_path: Optional[str] = None,
        llm: Any = None,
    ):
        self.db_path = _resolve_safe_db(db_path)
        self.log_path = Path(log_path) if log_path else (ROOT_DIR / LOG_PATH).resolve()
        self.llm = llm
        self._lock = threading.RLock()
        self._brain: Optional[Brain] = None
        self._last_trace: dict[str, Any] = {}
        self._chat_history: list[dict[str, Any]] = []

    def _ensure_brain(self) -> Brain:
        if self._brain is None:
            self._brain = Brain(
                db_path=str(self.db_path),
                llm=self.llm,
                log_path=str(self.log_path),
            )
            self._brain.start_background()
        return self._brain

    def switch_db(self, new_db: str) -> dict[str, Any]:
        with self._lock:
            resolved = _resolve_safe_db(new_db)
            if resolved != self.db_path:
                if self._brain is not None:
                    self._brain.shutdown()
                    self._brain = None
                self.db_path = resolved
                self._last_trace = {}
                self._chat_history = []
            return self.snapshot()

    def snapshot(self, db_override: Optional[str] = None) -> dict[str, Any]:
        with self._lock:
            target = _resolve_safe_db(db_override) if db_override else self.db_path
            snap = read_snapshot_from_disk(target, self.log_path)
            snap["last_trace"] = self._last_trace if target == self.db_path else {}
            snap["chat_history"] = self._chat_history[-20:] if target == self.db_path else []
            snap["interactive_active"] = self._brain is not None
            return snap

    def chat(self, text: str) -> dict[str, Any]:
        with self._lock:
            brain = self._ensure_brain()
            reply = brain.process(text)
            self._last_trace = dict(brain.last_trace)
            self._chat_history.append(
                {
                    "user": text,
                    "assistant": reply,
                    "trace": self._last_trace,
                }
            )
            snap = self.snapshot()
            snap["reply"] = reply
            return snap

    def sleep(self) -> dict[str, Any]:
        with self._lock:
            brain = self._ensure_brain()
            report = brain.sleep()
            snap = self.snapshot()
            snap["sleep_report"] = report
            return snap

    def dmn_tick(self) -> dict[str, Any]:
        with self._lock:
            brain = self._ensure_brain()
            tick_result = brain.background.tick()
            snap = self.snapshot()
            snap["dmn_tick"] = tick_result
            return snap

    def shutdown(self) -> None:
        with self._lock:
            if self._brain is not None:
                self._brain.shutdown()
                self._brain = None


def create_server(
    host: str = MONITOR_HOST,
    port: int = MONITOR_PORT,
    runtime: Optional[MonitorRuntime] = None,
) -> tuple[ThreadingHTTPServer, MonitorRuntime]:
    rt = runtime or MonitorRuntime()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                html = DASHBOARD_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if parsed.path == "/api/state":
                qs = parse_qs(parsed.query)
                db_arg = qs.get("db", [None])[0]
                self._send_json(HTTPStatus.OK, rt.snapshot(db_override=db_arg))
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            body = self._read_json_body()
            try:
                if parsed.path == "/api/chat":
                    text = str(body.get("text", "")).strip()
                    if not text:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Empty message"})
                        return
                    self._send_json(HTTPStatus.OK, rt.chat(text))
                    return
                if parsed.path == "/api/sleep":
                    self._send_json(HTTPStatus.OK, rt.sleep())
                    return
                if parsed.path == "/api/dmn_tick":
                    self._send_json(HTTPStatus.OK, rt.dmn_tick())
                    return
                if parsed.path == "/api/switch_db":
                    db_arg = str(body.get("db_path", "")).strip()
                    if not db_arg:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "db_path required"})
                        return
                    self._send_json(HTTPStatus.OK, rt.switch_db(db_arg))
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    server = ThreadingHTTPServer((host, port), Handler)
    return server, rt

