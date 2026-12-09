"""Rebuild all V2 publication figures for 23_J26_Matroid_Phase_Correction."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PAPER_DIR = ROOT.parent
SHARED = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
COMPILE_TIKZ = SHARED / "compile_tikz.py"
OV = PAPER_DIR / "overleaf_package"


def main() -> None:
    tex_p = ROOT / "fig1" / "fig1.tikz.tex"
    subprocess.run(
        [
            sys.executable,
            str(COMPILE_TIKZ),
            str(tex_p),
            str(ROOT / "fig1"),
            "fig1",
            "--overleaf-pdf", str(OV / "fig1.pdf"),
            "--dpi", "600",
        ],
        check=True,
    )
    for stem in ("fig2", "fig3", "fig4", "fig5"):
        subprocess.run([sys.executable, str(ROOT / stem / "script.py")], check=True)


if __name__ == "__main__":
    main()
