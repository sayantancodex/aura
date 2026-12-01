import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import requests

import aura.monitor.server as monitor_server
from aura.monitor.server import MonitorRuntime, create_server
from tests.test_brain_architecture import FakeLanguageModel


class MonitorServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self.tmpdir.name)
        (self.tmp_root / "data").mkdir(parents=True, exist_ok=True)
        (self.tmp_root / "logs").mkdir(parents=True, exist_ok=True)
        self.db_rel = "data/test_monitor.sqlite3"
        self.log_path = self.tmp_root / "logs" / "aura.log"

        self.root_patch = patch.object(monitor_server, "ROOT_DIR", self.tmp_root)
        self.root_patch.start()

        self.runtime = MonitorRuntime(
            db_path=self.db_rel,
            log_path=str(self.log_path),
            llm=FakeLanguageModel(),
        )
        self.server, _ = create_server(host="127.0.0.1", port=0, runtime=self.runtime)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.runtime.shutdown()
        self.root_patch.stop()
        self.tmpdir.cleanup()

    def test_dashboard_and_live_api_endpoints(self) -> None:
        base = f"http://127.0.0.1:{self.port}"

        html_resp = requests.get(f"{base}/", timeout=3)
        self.assertEqual(html_resp.status_code, 200)
        self.assertIn("AURA — Live Brain Visualization Monitor", html_resp.text)

        state_resp = requests.get(f"{base}/api/state", timeout=3)
        self.assertEqual(state_resp.status_code, 200)
        state = state_resp.json()
        self.assertEqual(state["self_model"]["turns"], 0)

        chat_resp = requests.post(
            f"{base}/api/chat",
            json={"text": "Thanks, hippocampal memory worked great!"},
            timeout=5,
        )
        self.assertEqual(chat_resp.status_code, 200)
        chat_data = chat_resp.json()
        self.assertEqual(chat_data["self_model"]["turns"], 1)
        self.assertEqual(len(chat_data["episodes"]), 1)
        self.assertGreaterEqual(len(chat_data["log_lines"]), 1)
        self.assertIn("feelings", chat_data)
        self.assertEqual(chat_data["feelings"]["taxonomy_categories"], 14)
        self.assertEqual(chat_data["feelings"]["taxonomy_entries"], 280)

        dmn_resp = requests.post(f"{base}/api/dmn_tick", json={}, timeout=5)
        self.assertEqual(dmn_resp.status_code, 200)
        self.assertTrue(dmn_resp.json()["dmn_tick"]["replayed"])

        sleep_resp = requests.post(f"{base}/api/sleep", json={}, timeout=5)
        self.assertEqual(sleep_resp.status_code, 200)
        self.assertGreaterEqual(sleep_resp.json()["sleep_report"]["facts_added"], 1)

        # Path traversal outside data/ or logs/ falls back safely to default DB.
        switch_resp = requests.post(
            f"{base}/api/switch_db",
            json={"db_path": "../../outside.sqlite3"},
            timeout=3,
        )
        self.assertEqual(switch_resp.status_code, 200)
        self.assertNotIn("outside.sqlite3", json.dumps(switch_resp.json()["db_path"]))


if __name__ == "__main__":
    unittest.main()
