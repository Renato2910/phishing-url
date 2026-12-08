"""Verifica que o executor protege a árvore dos artefatos de origem."""

from pathlib import Path
import subprocess
import sys


def test_reproduction_refuses_output_inside_historical_data(tmp_path):
    source = tmp_path / "historical"
    source.mkdir()
    output = source / "data" / "reproduced"
    script = Path(__file__).resolve().parents[1] / "scripts" / "reproduce.py"

    result = subprocess.run(
        [sys.executable, "-B", str(script), "full", "--source", str(source), "--output", str(output)],
        capture_output=True,
    )

    assert result.returncode == 2
    assert b"resultados originais" in result.stderr
    assert not output.exists()
