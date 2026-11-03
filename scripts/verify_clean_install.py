"""Build a wheel and reproduce offline results in a new isolated installation.

Run with Python 3.14 after installing requirements-dev.txt. Dependency installation
requires network access; the synthetic experiment itself is offline.
"""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="gold-clean-") as temporary:
        temp = Path(temporary)
        dist = temp / "dist"
        subprocess.run(
            [sys.executable, "-m", "build", "--wheel", "--outdir", str(dist)],
            cwd=root,
            check=True,
        )
        env = temp / "venv"
        subprocess.run([sys.executable, "-m", "venv", str(env)], check=True)
        python = env / (
            "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
        )
        wheel = next(dist.glob("*.whl"))
        subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "-r",
                str(root / "requirements-reproduction.txt"),
                str(wheel),
            ],
            cwd=temp,
            check=True,
        )
        result_dir = temp / "results"
        subprocess.run(
            [
                str(python),
                "-I",
                "-m",
                "gold_volatility",
                "reproduce",
                "--reports",
                str(result_dir),
            ],
            cwd=temp,
            check=True,
        )
        actual = json.loads((result_dir / "synthetic_result.json").read_text())
        expected = json.loads(
            (root / "reports/reproduction/reference.json").read_text()
        )
        for key, value in expected.items():
            if isinstance(value, float):
                if not math.isclose(actual[key], value, rel_tol=1e-10, abs_tol=1e-12):
                    raise RuntimeError(f"Mismatch: {key}: {actual[key]} != {value}")
            elif actual[key] != value:
                raise RuntimeError(f"Mismatch: {key}")
        print(
            "PASS: installed wheel reproduced synthetic reference outside source tree"
        )


if __name__ == "__main__":
    main()
