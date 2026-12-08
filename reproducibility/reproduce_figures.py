"""Reproduce all V2 vector figures from frozen CSVs for 23_J26."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    subprocess.run([sys.executable, str(ROOT / "figures_studio" / "_rebuild_v2_figures.py")], check=True)


if __name__ == "__main__":
    main()
