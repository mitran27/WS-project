"""Screenshots of the running answer engine for the paper (paper/figs/app-*.png).

    python main.py serve                                   # in one terminal (or: serve --replay)
    python part3_application/screenshots.py                # in another; writes paper/figs/app-{list,single,handoff}.png

Each screenshot is the real page in headless Chrome, opened at ?bare=1&q=<question> (bare hides the rows of
example questions), so the page asks the server and draws
the answer exactly as a user would see it. The three questions are the paper's examples: a list of three articles,
a single answer, and a hand-off to a person.
"""
import argparse
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SHOTS = {"list": "my battery drains overnight even when the bike is switched off",
         "single": "what does error E05 mean",
         "handoff": "does the bike come with a helmet"}
OUT = Path(__file__).resolve().parents[1] / "paper" / "figs"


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
        print(png, file=sys.stderr)


if __name__ == "__main__":
    main()
