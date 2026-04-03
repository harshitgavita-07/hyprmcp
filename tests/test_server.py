"""
Tests for hyprmcp server.

Covers run_hyprctl_command, Ollama backend functions, and all MCP tools.
No live Hyprland session or Ollama instance required.
"""

import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import hyprmcp.server as srv


# ─── run_hyprctl_command ──────────────────────────────────────────────────────

class TestRunHyprctlCommand(unittest.TestCase):

    def test_missing_signature_returns_error(self):
        with patch.dict(os.environ, {}, clear=True):
            result = srv.run_hyprctl_command(["version"])
        self.assertIn("HYPRLAND_INSTANCE_SIGNATURE", result)

    def test_successful_command_returns_stdout(self):
        completed = MagicMock()
        completed.stdout = "Hyprland v0.40.0\n"
        completed.returncode = 0

        with patch.dict(os.environ, {"HYPRLAND_INSTANCE_SIGNATURE": "sig"}):
            with patch("subprocess.run", return_value=completed) as mock_run:
                result = srv.run_hyprctl_command(["version"])

        self.assertEqual(result, "Hyprland v0.40.0")
        mock_run.assert_called_once()

    def test_called_process_error_returns_formatted_message(self):
        import subprocess
        err = subprocess.CalledProcessError(1, ["hyprctl", "bad"])
        err.stdout = "nothing"
        err.stderr = "unknown command"

        with patch.dict(os.environ, {"HYPRLAND_INSTANCE_SIGNATURE": "sig"}):
            with patch("subprocess.run", side_effect=err):
                result = srv.run_hyprctl_command(["bad"])

        self.assertIn("Error running command", result)
        self.assertIn("unknown command", result)

    def test_generic_exception_returns_unexpected_error(self):
        with patch.dict(os.environ, {"HYPRLAND_INSTANCE_SIGNATURE": "sig"}):
            with patch("subprocess.run", side_effect=OSError("no hyprctl")):
                result = srv.run_hyprctl_command(["version"])
        self.assertIn("Unexpected error", result)

    def test_correct_args_passed_to_subprocess(self):
        completed = MagicMock()
        completed.stdout = "ok\n"
        completed.returncode = 0

        with patch.dict(os.environ, {"HYPRLAND_INSTANCE_SIGNATURE": "sig"}):
            with patch("subprocess.run", return_value=completed) as mock_run:
                srv.run_hyprctl_command(["dispatch", "workspace", "2"])

        args = mock_run.call_args[0][0]
        self.assertEqual(args, ["hyprctl", "dispatch", "workspace", "2"])


# ─── _ollama_available ────────────────────────────────────────────────────────

class TestOllamaAvailable(unittest.TestCase):

    def test_returns_true_when_ollama_running(self):
        resp = MagicMock()
        resp.status = 200
        resp.__enter__ = lambda s: s
        resp.__exit__ = MagicMock(return_value=False)

        with patch("urllib.request.urlopen", return_value=resp):
            self.assertTrue(srv._ollama_available())

    def test_returns_false_on_url_error(self):
        import urllib.error
        with patch("urllib.request.urlopen",
                   side_effect=urllib.error.URLError("refused")):
            self.assertFalse(srv._ollama_available())

    def test_returns_false_on_os_error(self):
        with patch("urllib.request.urlopen", side_effect=OSError("timeout")):
            self.assertFalse(srv._ollama_available())


# ─── _ollama_models ───────────────────────────────────────────────────────────

class TestOllamaModels(unittest.TestCase):

    def _mock_urlopen(self, body: dict):
        resp = MagicMock()
        resp.read.return_value = json.dumps(body).encode()
        resp.__enter__ = lambda s: s
        resp.__exit__ = MagicMock(return_value=False)
        return resp

    def test_returns_model_names(self):
        resp = self._mock_urlopen(
            {"models": [{"name": "llama3.2"}, {"name": "qwen2.5:7b"}]}
        )
        with patch("urllib.request.urlopen", return_value=resp):
            self.assertEqual(srv._ollama_models(), ["llama3.2", "qwen2.5:7b"])

    def test_returns_empty_on_error(self):
        import urllib.error
        with patch("urllib.request.urlopen",
                   side_effect=urllib.error.URLError("down")):
            self.assertEqual(srv._ollama_models(), [])

    def test_returns_empty_on_empty_list(self):
        resp = self._mock_urlopen({"models": []})
        with patch("urllib.request.urlopen", return_value=resp):
            self.assertEqual(srv._ollama_models(), [])


# ─── ask_ollama ───────────────────────────────────────────────────────────────

class TestAskOllama(unittest.TestCase):
    """Patch the high-level helpers so we're testing ask_ollama logic only."""

    def test_returns_error_when_not_available(self):
        with patch.object(srv, "_ollama_available", return_value=False):
            result = srv.ask_ollama("hello")
        self.assertIn("not running", result.lower())

    def test_returns_error_when_no_model(self):
        with patch.object(srv, "_ollama_available", return_value=True):
            with patch.object(srv, "_resolve_model", return_value=""):
                result = srv.ask_ollama("hello")
        self.assertIn("No models", result)

    def test_returns_model_response(self):
        gen_resp = MagicMock()
        gen_resp.read.return_value = json.dumps(
            {"response": "Workspace 2 is active."}
        ).encode()
        gen_resp.__enter__ = lambda s: s
        gen_resp.__exit__ = MagicMock(return_value=False)

        with patch.object(srv, "_ollama_available", return_value=True):
            with patch.object(srv, "_resolve_model", return_value="llama3.2"):
                with patch("urllib.request.urlopen", return_value=gen_resp):
                    result = srv.ask_ollama("What workspace?")

        self.assertEqual(result, "Workspace 2 is active.")

    def test_passes_context_in_prompt(self):
        captured = {}
        gen_resp = MagicMock()
        gen_resp.read.return_value = json.dumps({"response": "ok"}).encode()
        gen_resp.__enter__ = lambda s: s
        gen_resp.__exit__ = MagicMock(return_value=False)

        def capture(req, timeout=None):
            captured["payload"] = json.loads(req.data)
            return gen_resp

        with patch.object(srv, "_ollama_available", return_value=True):
            with patch.object(srv, "_resolve_model", return_value="llama3.2"):
                with patch("urllib.request.urlopen", side_effect=capture):
                    srv.ask_ollama("What app?", context='{"active": "kitty"}')

        self.assertIn("active", captured["payload"]["prompt"])

    def test_url_error_on_generate_returns_failure_message(self):
        import urllib.error

        with patch.object(srv, "_ollama_available", return_value=True):
            with patch.object(srv, "_resolve_model", return_value="llama3.2"):
                with patch("urllib.request.urlopen",
                           side_effect=urllib.error.URLError("timeout")):
                    result = srv.ask_ollama("hello")

        self.assertIn("failed", result.lower())


# ─── MCP tool smoke tests ─────────────────────────────────────────────────────

class TestMCPToolSmoke(unittest.TestCase):

    def setUp(self):
        self.completed = MagicMock()
        self.completed.stdout = '{"ok": true}\n'
        self.completed.returncode = 0
        os.environ["HYPRLAND_INSTANCE_SIGNATURE"] = "smoke-test-sig"

    def tearDown(self):
        os.environ.pop("HYPRLAND_INSTANCE_SIGNATURE", None)

    def _run(self, fn, *args, **kwargs):
        with patch("subprocess.run", return_value=self.completed):
            return fn(*args, **kwargs)

    def test_get_version(self):
        self.assertIsInstance(self._run(srv.get_version), str)

    def test_list_monitors(self):
        self.assertIsInstance(self._run(srv.list_monitors), str)

    def test_list_workspaces(self):
        self.assertIsInstance(self._run(srv.list_workspaces), str)

    def test_list_clients(self):
        self.assertIsInstance(self._run(srv.list_clients), str)

    def test_list_devices(self):
        self.assertIsInstance(self._run(srv.list_devices), str)

    def test_get_active_window(self):
        self.assertIsInstance(self._run(srv.get_active_window), str)

    def test_list_layers(self):
        self.assertIsInstance(self._run(srv.list_layers), str)

    def test_get_splash(self):
        self.assertIsInstance(self._run(srv.get_splash), str)

    def test_dispatch_command(self):
        self.assertIsInstance(self._run(srv.dispatch_command, "workspace", "2"), str)

    def test_set_keyword(self):
        self.assertIsInstance(
            self._run(srv.set_keyword, "decoration:rounding", "8"), str
        )

    def test_reload_config(self):
        self.assertIsInstance(self._run(srv.reload_config), str)

    def test_enter_kill_mode(self):
        self.assertIsInstance(self._run(srv.enter_kill_mode), str)


# ─── Ollama status + ask_about_compositor ────────────────────────────────────

class TestOllamaTools(unittest.TestCase):

    def test_ollama_status_when_down(self):
        with patch.object(srv, "_ollama_available", return_value=False):
            result = srv.ollama_status()
        self.assertIn("NOT running", result)

    def test_ollama_status_when_up(self):
        with patch.object(srv, "_ollama_available", return_value=True):
            with patch.object(srv, "_ollama_models",
                              return_value=["llama3.2", "gemma3"]):
                with patch.object(srv, "_resolve_model", return_value="llama3.2"):
                    result = srv.ollama_status()
        self.assertIn("llama3.2", result)
        self.assertIn("2", result)  # model count

    def test_ask_about_compositor_gathers_context(self):
        hyprctl_out = MagicMock()
        hyprctl_out.stdout = '{"class": "kitty"}\n'
        hyprctl_out.returncode = 0

        gen_resp = MagicMock()
        gen_resp.read.return_value = json.dumps(
            {"response": "You have kitty open."}
        ).encode()
        gen_resp.__enter__ = lambda s: s
        gen_resp.__exit__ = MagicMock(return_value=False)

        with patch.dict(os.environ, {"HYPRLAND_INSTANCE_SIGNATURE": "sig"}):
            with patch("subprocess.run", return_value=hyprctl_out):
                with patch.object(srv, "_ollama_available", return_value=True):
                    with patch.object(srv, "_resolve_model", return_value="llama3.2"):
                        with patch("urllib.request.urlopen", return_value=gen_resp):
                            result = srv.ask_about_compositor("What's open?")

        self.assertEqual(result, "You have kitty open.")

    def test_ask_ollama_raw(self):
        gen_resp = MagicMock()
        gen_resp.read.return_value = json.dumps({"response": "pong"}).encode()
        gen_resp.__enter__ = lambda s: s
        gen_resp.__exit__ = MagicMock(return_value=False)

        with patch.object(srv, "_ollama_available", return_value=True):
            with patch.object(srv, "_resolve_model", return_value="llama3.2"):
                with patch("urllib.request.urlopen", return_value=gen_resp):
                    result = srv.ask_ollama_raw("ping")

        self.assertEqual(result, "pong")


if __name__ == "__main__":
    unittest.main(verbosity=2)
