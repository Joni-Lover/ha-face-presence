"""Tests of the report server with fake checks; the real ones need the hardware."""

import http.client
import json
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hardware_check"))
# fcntl exists only on Linux, and only the camera needs it
sys.modules.setdefault("fcntl", mock.Mock())
import checks  # noqa: E402
import server  # noqa: E402

FAKE = """
import os, sys, time
name, answer = sys.argv[1:]
print("library noise")
if name == "good":
    open(answer, "w").write('{"fps": 30}')
elif name == "crash":
    os._exit(139)
elif name == "hang":
    sys.stdout.flush()
    time.sleep(30)
elif name == "error":
    raise RuntimeError("no camera")
"""


class RunCheck(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.script = Path(folder.name) / "fake.py"
        self.script.write_text(FAKE)

    def test_result(self) -> None:
        self.assertEqual(server.run_check("good", self.script), {"ok": True, "fps": 30})

    def test_error_is_explained(self) -> None:
        result = server.run_check("error", self.script)
        self.assertFalse(result["ok"])
        self.assertIn("RuntimeError: no camera", result["log"][-1])

    def test_crash(self) -> None:
        self.assertFalse(server.run_check("crash", self.script)["ok"])

    def test_silent_success_is_a_failure(self) -> None:
        self.assertFalse(server.run_check("nothing", self.script)["ok"])

    def test_hang(self) -> None:
        result = server.run_check("hang", self.script, timeout=3)
        self.assertEqual(result["error"], "no answer in time")


class ReportTest(unittest.TestCase):
    def run_all(self, forget) -> server.Report:
        report = server.Report()
        with (
            mock.patch.object(server, "run_check", side_effect=lambda name: {"ok": name != "hailo"}),
            mock.patch.object(server, "forget_network", forget),
        ):
            report.running.acquire()
            report._run()
        return report

    def test_a_failed_check_does_not_stop_the_others(self) -> None:
        forget = mock.Mock()
        report = self.run_all(forget)
        self.assertEqual(list(report.results), list(checks.CHECKS))
        forget.assert_called_once()  # the camera is left in plain video mode
        self.assertFalse(report.running.locked())

    def test_camera_that_cannot_be_reset(self) -> None:
        self.assertFalse(self.run_all(mock.Mock(side_effect=OSError("busy"))).running.locked())


class PageTest(unittest.TestCase):
    def setUp(self) -> None:
        self.report = server.Report()
        self.report.results = {"camera": {"ok": False, "log": ["<script>"]}}
        self.report.start = mock.Mock()
        handler = type("Handler", (server.Page,), {"report": self.report})
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.port = httpd.server_port

    def request(self, method: str, path: str) -> tuple[int, bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        self.addCleanup(connection.close)
        connection.request(method, path)
        response = connection.getresponse()
        return response.status, response.read()

    def test_page_escapes_logs(self) -> None:
        status, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertNotIn(b"<script>", body)

    def test_report(self) -> None:
        status, body = self.request("GET", "/report.json")
        self.assertEqual((status, json.loads(body)["results"]), (200, self.report.results))

    def test_run_again(self) -> None:
        self.assertEqual(self.request("POST", "/run")[0], 303)
        self.report.start.assert_called_once()

    def test_unknown_pages(self) -> None:
        self.assertEqual(self.request("GET", "/../checks.py")[0], 404)
        self.assertEqual(self.request("POST", "/")[0], 404)

    def test_only_home_assistant_gets_the_picture(self) -> None:
        with mock.patch.object(server, "ALLOWED", {"172.30.32.2"}):
            for method, path in (("GET", "/"), ("GET", "/snapshot.jpg"), ("POST", "/run")):
                self.assertEqual(self.request(method, path)[0], 403)
        self.report.start.assert_not_called()


if __name__ == "__main__":
    unittest.main()
