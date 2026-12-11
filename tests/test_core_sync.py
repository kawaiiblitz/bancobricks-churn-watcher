"""Guard: the Agent Bricks project must ship the same core as src/ (run scripts/sync_core.sh)."""
import filecmp
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_agentbricks_core_in_sync():
    src, dst = ROOT / "src" / "churn_watcher_core", ROOT / "churn_watcher_agentbricks" / "churn_watcher_core"
    files = sorted(p.name for p in src.glob("*.py"))
    assert files == sorted(p.name for p in dst.glob("*.py"))
    match, mismatch, errors = filecmp.cmpfiles(src, dst, files, shallow=False)
    assert not mismatch and not errors, f"run scripts/sync_core.sh (drift: {mismatch or errors})"
