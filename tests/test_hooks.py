import importlib.util

from .conftest import ROOT

spec = importlib.util.spec_from_file_location("guard", ROOT / "tools" / "hooks" / "guard.py")
assert spec and spec.loader
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def edit(path: str, text: str = "x = 1") -> dict:
    return {"tool_name": "Edit", "tool_input": {"file_path": str(ROOT / path), "new_string": text}}


def test_generated_and_frozen_files_are_blocked():
    assert "generated" in guard.check(edit("README.md"))
    assert "held-out record" in guard.check(edit("results/heldout.lock"))


def test_real_face_datasets_are_refused():
    assert "synthetic" in guard.check(edit("src/fap/world/dataset.py", "load('LFW')"))
    assert guard.check(edit("src/fap/world/dataset.py", "x = 2")) is None


def test_heldout_and_network_commands_are_blocked():
    assert guard.check({"tool_name": "Bash", "tool_input": {"command": "uv run fap heldout"}})
    assert guard.check({"tool_name": "Bash", "tool_input": {"command": "curl https://example.com"}})
