import subprocess
import sys
from pathlib import Path


def test_example_runs_without_opening_a_browser(tmp_path):
    project_root = Path(__file__).resolve().parents[1]

    result = subprocess.run(
        [sys.executable, str(project_root / "main.py"), "--no-show"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "centers:" in result.stdout
    assert (tmp_path / "plot.html").is_file()
