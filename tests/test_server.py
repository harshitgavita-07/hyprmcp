"""Tests for the Hyprland MCP server without requiring a live session."""

import os
import subprocess
import unittest
from unittest.mock import MagicMock, patch

import hyprmcp.server as srv


class TestRunHyprctlCommand(unittest.TestCase):
    def test_missing_signature_returns_error(self):
        with patch.dict(os.environ, {}, clear=True):
            result = srv.run_hyprctl_command(["version"])

        self.assertEqual(
            result,
            "Error: HYPRLAND_INSTANCE_SIGNATURE is not set.",
        )

    def test_successful_command_returns_stripped_stdout(self):
        completed = MagicMock(stdout="Hyprland v0.40.0\n")

        with (
            patch.dict(os.environ, {"HYPRLAND_INSTANCE_SIGNATURE": "sig"}),
            patch.object(subprocess, "run", return_value=completed) as mock_run,
        ):
            result = srv.run_hyprctl_command(["version"])

        self.assertEqual(result, "Hyprland v0.40.0")
        mock_run.assert_called_once_with(
            ["hyprctl", "version"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=mock_run.call_args.kwargs["env"],
        )
        self.assertEqual(
            mock_run.call_args.kwargs["env"]["HYPRLAND_INSTANCE_SIGNATURE"],
            "sig",
        )

    def test_called_process_error_returns_command_details(self):
        error = subprocess.CalledProcessError(
            1,
            ["hyprctl", "bad"],
            output="partial output\n",
            stderr="unknown command\n",
        )

        with (
            patch.dict(os.environ, {"HYPRLAND_INSTANCE_SIGNATURE": "sig"}),
            patch.object(subprocess, "run", side_effect=error),
        ):
            result = srv.run_hyprctl_command(["bad"])

        self.assertIn("Error running command: hyprctl bad", result)
        self.assertIn("Return code: 1", result)
        self.assertIn("partial output", result)
        self.assertIn("unknown command", result)

    def test_generic_exception_returns_unexpected_error(self):
        with (
            patch.dict(os.environ, {"HYPRLAND_INSTANCE_SIGNATURE": "sig"}),
            patch.object(subprocess, "run", side_effect=OSError("no hyprctl")),
        ):
            result = srv.run_hyprctl_command(["version"])

        self.assertEqual(result, "Unexpected error: no hyprctl")


class TestMCPTools(unittest.TestCase):
    def assert_tool_command(self, tool, expected, *args):
        with patch.object(srv, "run_hyprctl_command", return_value="ok") as run:
            result = tool(*args)

        self.assertEqual(result, "ok")
        run.assert_called_once_with(expected)

    def test_get_version(self):
        self.assert_tool_command(srv.get_version, ["version"])

    def test_list_monitors(self):
        self.assert_tool_command(srv.list_monitors, ["monitors", "-j"])

    def test_list_workspaces(self):
        self.assert_tool_command(srv.list_workspaces, ["workspaces", "-j"])

    def test_list_clients(self):
        self.assert_tool_command(srv.list_clients, ["clients", "-j"])

    def test_list_devices(self):
        self.assert_tool_command(srv.list_devices, ["devices", "-j"])

    def test_get_active_window(self):
        self.assert_tool_command(srv.get_active_window, ["activewindow", "-j"])

    def test_list_layers(self):
        self.assert_tool_command(srv.list_layers, ["layers", "-j"])

    def test_get_splash(self):
        self.assert_tool_command(srv.get_splash, ["splash"])

    def test_dispatch_command(self):
        self.assert_tool_command(
            srv.dispatch_command,
            ["dispatch", "workspace", "2"],
            "workspace",
            "2",
        )

    def test_set_keyword(self):
        self.assert_tool_command(
            srv.set_keyword,
            ["keyword", "decoration:rounding", "8"],
            "decoration:rounding",
            "8",
        )

    def test_reload_config(self):
        self.assert_tool_command(srv.reload_config, ["reload"])

    def test_enter_kill_mode(self):
        self.assert_tool_command(srv.enter_kill_mode, ["kill"])


if __name__ == "__main__":
    unittest.main()
