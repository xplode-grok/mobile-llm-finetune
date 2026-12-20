import os
import stat
from pathlib import Path

import pytest

from pipeline.cli import main
from pipeline.sft.guard import GamingGuard, resolve_command
from tests.conftest import LUMEN_RECIPE, ROOT

SCRIPT = ROOT / "scripts" / "gaming_guard.sh"


def fake_cmd(tmp_path: Path, code: int, name: str = "guard.sh") -> Path:
    p = tmp_path / name
    p.write_text(f'#!/usr/bin/env bash\necho "args: $@"\nexit {code}\n')
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return p


def test_disabled_guard_is_free():
    assert GamingGuard(enabled=False).check().busy is False


def test_fake_command_free_and_busy(tmp_path):
    free = GamingGuard(enabled=True, command=["bash", str(fake_cmd(tmp_path, 0, "free.sh"))])
    busy = GamingGuard(enabled=True, command=["bash", str(fake_cmd(tmp_path, 1, "busy.sh"))])
    assert free.check().busy is False
    res = busy.check()
    assert res.busy is True and res.returncode == 1


def test_processes_are_passed_to_command(tmp_path):
    g = GamingGuard(enabled=True, command=["bash", str(fake_cmd(tmp_path, 0))], processes=["BlackDesert64.exe", "Wow*.exe"])
    assert "BlackDesert64.exe Wow*.exe" in g.check().detail


def test_missing_or_unrunnable_command_is_busy(tmp_path):
    assert GamingGuard(enabled=True, command=[]).check().busy is True
    assert GamingGuard(enabled=True, command=[str(tmp_path / "does-not-exist")]).check().busy is True


def test_periodic_schedule():
    g = GamingGuard(enabled=True, command=["true"], check_every_steps=25)
    assert not g.due(0) and not g.due(24) and g.due(25) and g.due(50)


def test_resolve_command_against_repo_root():
    cmd = resolve_command(["bash", "scripts/gaming_guard.sh"], [ROOT])
    assert Path(cmd[1]).is_absolute() and Path(cmd[1]).exists()


def _tasklist(tmp_path: Path, names: list[str]) -> Path:
    p = tmp_path / "tasklist_fake"
    lines = "".join(f'''printf '"%s","100","Console","1","1,000 K"\\r\\n' "{n}"\n''' for n in names)
    p.write_text("#!/usr/bin/env bash\n" + lines)
    p.chmod(0o755)
    return p


@pytest.mark.parametrize("names,expected", [
    (["chrome.exe", "BlackDesert64.exe"], 1),
    (["chrome.exe", "WowClassic.exe"], 1),
    (["chrome.exe", "MonsterHunterWilds.exe"], 1),
    (["chrome.exe", "MonsterHunterWorld.exe"], 1),
    (["chrome.exe", "explorer.exe"], 0),
])
def test_guard_script_with_fake_tasklist(tmp_path, monkeypatch, names, expected):
    monkeypatch.setenv("MLF_ALLOW_TEST_TASKLIST", "1")
    monkeypatch.setenv("MLF_TASKLIST", str(_tasklist(tmp_path, names)))
    g = GamingGuard.from_config({"enabled": True, "command": ["bash", "scripts/gaming_guard.sh"],
                                 "processes": ["BlackDesert64.exe", "Wow*.exe",
                                               "MonsterHunterWilds.exe", "MonsterHunter*"]}, [ROOT])
    res = g.check()
    assert res.returncode == expected, res.detail
    assert res.busy is (expected != 0)


def test_guard_script_defaults_to_absolute_tasklist():
    text = SCRIPT.read_text()
    assert "/mnt/c/Windows/System32/tasklist.exe" in text
    assert "MLF_TASKLIST" in text
    assert "MLF_ALLOW_TEST_TASKLIST" in text
    assert "test-only" in text


def test_guard_script_ignores_tasklist_without_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("MLF_ALLOW_TEST_TASKLIST", raising=False)
    monkeypatch.setenv("MLF_TASKLIST", str(_tasklist(tmp_path, ["BlackDesert64.exe"])))
    g = GamingGuard.from_config({"enabled": True, "command": ["bash", str(SCRIPT)],
                                 "processes": ["BlackDesert64.exe"]}, [ROOT])
    res = g.check()
    # Without the test opt-in the fake tasklist is ignored; missing Windows binary is unknown/busy.
    assert res.returncode == 2 and res.busy


def test_guard_script_without_tasklist_is_unknown(monkeypatch):
    monkeypatch.setenv("MLF_ALLOW_TEST_TASKLIST", "1")
    monkeypatch.setenv("MLF_TASKLIST", "definitely-not-a-command")
    g = GamingGuard.from_config({"enabled": True, "command": ["bash", str(SCRIPT)], "processes": ["Wow*.exe"]})
    res = g.check()
    assert res.returncode == 2 and res.busy


def test_guard_check_cli_exit_code(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MLF_ALLOW_TEST_TASKLIST", "1")
    monkeypatch.setenv("MLF_TASKLIST", str(_tasklist(tmp_path, ["BlackDesert64.exe"])))
    assert main(["guard-check", "--recipe", str(LUMEN_RECIPE)]) == 75
    monkeypatch.setenv("MLF_TASKLIST", str(_tasklist(tmp_path, ["chrome.exe"])))
    assert main(["guard-check", "--recipe", str(LUMEN_RECIPE)]) == 0
