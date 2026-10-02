import subprocess
import sys
from pathlib import Path


def test_package_and_lightweight_exports_defer_optional_dependencies():
    repo_root = Path(__file__).resolve().parents[1]
    code = """
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "src"))
optional = {"pandas", "matplotlib", "librosa", "h5py"}

import salford_acoustic_lab_tools
from salford_acoustic_lab_tools.common import dB
from salford_acoustic_lab_tools.measurement import generate_forward_sine_sweep

assert dB(1) == 0
time, sweep = generate_forward_sine_sweep(8000, 100, 1000, 0.01)
assert len(time) == len(sweep) == 80
loaded = {name.split(".")[0] for name in sys.modules} & optional
assert not loaded, f"unexpected optional imports: {sorted(loaded)}"
"""
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )