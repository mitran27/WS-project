"""Screenshots of the running answer engine (inference/screenshots/app-*.png; also paper/figs/ when that folder exists).

    python main.py serve                                   # in one terminal (or: serve --replay)
    python inference/screenshots.py                # in another; writes inference/screenshots/app-{bike,science,health,finance,noanswer}.png

Each screenshot is the real page in headless Chrome, opened at ?bare=1&q=<question> (bare hides the rows of
example questions), so the page asks the server and draws
the answer exactly as a user would see it. The five questions are the paper's examples (Section 5.8 and Appendix B), held-out questions whose decision is exactly
right: one per collection and one with no answer. The paper's figures were captured from a normal browser window
(screencapture -l <window id> on macOS, so the localhost address bar shows), with Chrome's "Keep in Dock" bar cut out.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SHOTS = {"bike": "what does error E05 mean",
         "science": "There is an inverse relationship between hip fractures and statin use.",
         "health": "Are Dental X-Rays Safe?",
         "finance": "How do I notify the IRS of a new member to an LLC?",
         "noanswer": "does the bike come with a helmet"}
OUT = Path(__file__).resolve().parent / "screenshots"
PAPER = Path(__file__).resolve().parents[1] / "paper" / "figs"   # the paper's copies, on the paper branch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="where the answer engine runs")
    ap.add_argument("--chrome", default=CHROME)
    ap.add_argument("--width", type=int, default=1000)
    ap.add_argument("--height", type=int, default=820)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, q in SHOTS.items():
        png = OUT / f"app-{name}.png"
        subprocess.run([a.chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--virtual-time-budget=15000",
                        f"--window-size={a.width},{a.height}", "--force-device-scale-factor=2",
                        f"--screenshot={png}", f"{a.url}/?bare=1&q={quote(q)}"], check=True, capture_output=True)
        if PAPER.is_dir():
            shutil.copy(png, PAPER / png.name)
        print(png, file=sys.stderr)


if __name__ == "__main__":
    main()
