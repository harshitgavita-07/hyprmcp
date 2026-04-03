from mcp.server.fastmcp import FastMCP
import os
import subprocess
import json
import urllib.request
import urllib.error

# ─── Ollama local backend ───────────────────────────────────────────────────
# If OLLAMA_HOST is set, hyprmcp can pass compositor context directly to a
# local Ollama model — no cloud API key required.
#
# Usage:
#   export OLLAMA_HOST=http://localhost:11434   # optional, this is the default
#   export OLLAMA_MODEL=llama3.2               # optional, falls back to any available
#   export HYPRLAND_INSTANCE_SIGNATURE=...
#
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "")


def _ollama_available() -> bool:
    """Return True if Ollama is running and reachable."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_HOST}/api/tags", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def _ollama_models() -> list[str]:
    """Return list of model names available in local Ollama."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_HOST}/api/tags", timeout=5) as r:
            data = json.loads(r.read())
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def _resolve_model() -> str:
    """Pick the best available model (OLLAMA_MODEL env → first available → '')."""
    if OLLAMA_MODEL:
        return OLLAMA_MODEL
    models = _ollama_models()
    return models[0] if models else ""


def ask_ollama(prompt: str, context: str = "") -> str:
    """
    Send a prompt to the local Ollama instance with optional compositor context.

    Args:
        prompt:  The user's natural language request.
        context: Optional JSON string of compositor state to include.

    Returns:
        The model's response, or an error message if Ollama is unreachable.
    """
    if not _ollama_available():
        return (
            f"Ollama is not running at {OLLAMA_HOST}. "
            "Start it with: ollama serve"
        )

    model = _resolve_model()
    if not model:
        return (
            "No models found in Ollama. "
            "Pull one with: ollama pull llama3.2"
        )

    system = (
        "You are an assistant controlling a Hyprland Wayland compositor. "
        "You have access to real-time window state, workspaces, and monitors. "
        "All inference runs locally — no data leaves this machine."
    )

    full_prompt = prompt
    if context:
        full_prompt = f"Compositor context:\n{context}\n\nRequest: {prompt}"

    payload = json.dumps({
        "model": model,
        "prompt": full_prompt,
        "system": system,
        "stream": False,
    }).encode()

    req = urllib.request.Request(
        f"{OLLAMA_HOST}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
            return data.get("response", "").strip()
    except urllib.error.URLError as e:
        return f"Ollama request failed: {e}"
    except Exception as e:
        return f"Unexpected error calling Ollama: {e}"


# ─── MCP server ─────────────────────────────────────────────────────────────

mcp = FastMCP(
    "Hyprland MCP",
    dependencies=["subprocess"],
)


def run_hyprctl_command(command: list) -> str:
    """Runs a hyprctl command and returns its output."""
    try:
        env = os.environ.copy()

        if "HYPRLAND_INSTANCE_SIGNATURE" not in env:
            return "Error: HYPRLAND_INSTANCE_SIGNATURE is not set."

        result = subprocess.run(
            ["hyprctl"] + command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        return result.stdout.strip()
    except subprocess.CalledProcessError as e:
        return (
            f"Error running command: {' '.join(['hyprctl'] + command)}\n"
            f"Return code: {e.returncode}\n"
            f"STDOUT:\n{e.stdout.strip()}\n"
            f"STDERR:\n{e.stderr.strip()}"
        )
    except Exception as e:
        return f"Unexpected error: {str(e)}"


# ─── Read-only compositor state ──────────────────────────────────────────────

@mcp.tool()
def get_version() -> str:
    """Returns the Hyprland version and build information."""
    return run_hyprctl_command(["version"])


@mcp.tool()
def list_monitors() -> str:
    """Lists all outputs with their properties."""
    return run_hyprctl_command(["monitors", "-j"])


@mcp.tool()
def list_workspaces() -> str:
    """Lists all workspaces with their properties."""
    return run_hyprctl_command(["workspaces", "-j"])


@mcp.tool()
def list_clients() -> str:
    """Lists all windows with their properties."""
    return run_hyprctl_command(["clients", "-j"])


@mcp.tool()
def list_devices() -> str:
    """Lists all connected input devices."""
    return run_hyprctl_command(["devices", "-j"])


@mcp.tool()
def get_active_window() -> str:
    """Returns the active window name."""
    return run_hyprctl_command(["activewindow", "-j"])


@mcp.tool()
def list_layers() -> str:
    """Lists all the layers."""
    return run_hyprctl_command(["layers", "-j"])


@mcp.tool()
def get_splash() -> str:
    """Returns the current random splash."""
    return run_hyprctl_command(["splash"])


# ─── Write / dispatch ────────────────────────────────────────────────────────

@mcp.tool()
def dispatch_command(dispatch: str, argument: str) -> str:
    """Calls a dispatcher with an argument."""
    return run_hyprctl_command(["dispatch", dispatch, argument])


@mcp.tool()
def set_keyword(keyword: str, value: str) -> str:
    """Sets a config keyword dynamically."""
    return run_hyprctl_command(["keyword", keyword, value])


@mcp.tool()
def reload_config() -> str:
    """Forces a reload of the config file."""
    return run_hyprctl_command(["reload"])


@mcp.tool()
def enter_kill_mode() -> str:
    """Enters kill mode to terminate an app by clicking on it."""
    return run_hyprctl_command(["kill"])


# ─── Ollama-powered tools ────────────────────────────────────────────────────

@mcp.tool()
def ollama_status() -> str:
    """
    Returns the status of the local Ollama instance.

    Shows whether Ollama is running, which host it's on,
    and which models are available — no cloud dependency.
    """
    if not _ollama_available():
        return (
            f"Ollama is NOT running at {OLLAMA_HOST}.\n"
            "Start it with: ollama serve\n"
            "Then pull a model: ollama pull llama3.2"
        )
    models = _ollama_models()
    active = _resolve_model()
    lines = [
        f"Ollama running at: {OLLAMA_HOST}",
        f"Active model: {active or '(none)'}",
        f"Available models ({len(models)}): {', '.join(models) or 'none'}",
    ]
    return "\n".join(lines)


@mcp.tool()
def ask_about_compositor(question: str) -> str:
    """
    Ask a natural language question about the current compositor state.

    Automatically gathers active window, workspace list, and monitor
    info as context, then sends everything to the local Ollama model.

    Requires Ollama to be running locally (no internet needed).

    Example:
        "Which workspace am I on and what windows are open?"
        "Suggest a tiling layout for my current apps"
    """
    # Gather live compositor state as context
    context_parts = {}

    active = run_hyprctl_command(["activewindow", "-j"])
    if not active.startswith("Error"):
        context_parts["active_window"] = active

    workspaces = run_hyprctl_command(["workspaces", "-j"])
    if not workspaces.startswith("Error"):
        context_parts["workspaces"] = workspaces

    monitors = run_hyprctl_command(["monitors", "-j"])
    if not monitors.startswith("Error"):
        context_parts["monitors"] = monitors

    context = json.dumps(context_parts, indent=2) if context_parts else ""
    return ask_ollama(question, context=context)


@mcp.tool()
def ask_ollama_raw(prompt: str) -> str:
    """
    Send any prompt directly to the local Ollama model without compositor context.

    Useful for general questions that don't need window/workspace state.
    Requires Ollama to be running locally.
    """
    return ask_ollama(prompt)


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    mcp.run()
