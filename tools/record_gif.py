"""Record docs/replay.gif from the live page, one frame at a time.

Needs Chrome, ffmpeg and `pip install playwright`. Run it from the repository root.
"""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import tempfile
import threading

from playwright.sync_api import sync_playwright

# Plays from the first drive: (index, starting second, camera).
SHOTS = [(1, 1.0, "behind"), (4, 1.2, "sideline"), (6, 1.0, "behind")]


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--chrome", default=None, help="Path to a Chrome binary")
    cli.add_argument("--fps", type=int, default=10)
    cli.add_argument("--width", type=int, default=720)
    cli.add_argument("--out", default="docs/replay.gif")
    args = cli.parse_args()

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory="docs"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chrome, args=[
            "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--no-sandbox"])
        page = browser.new_page(viewport={"width": 1140, "height": 600})
        page.goto(f"http://127.0.0.1:{server.server_port}/?film")
        page.wait_for_function("window.replay")
        frame = 0
        for play, start, camera in SHOTS:
            stop = page.evaluate(f"replay.plays()[{play}].whistle") + (1.4 if play == SHOTS[-1][0] else 0.9)
            for step in range(int((stop - start) * args.fps)):
                page.evaluate("([i, t, c]) => replay.seek(i, t, c)", [play, start + step / args.fps, camera])
                page.screenshot(path=f"{folder}/{frame:04d}.jpg", type="jpeg", quality=95)
                frame += 1
        browser.close()
        scale = f"scale={args.width}:-1:flags=lanczos"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(args.fps), "-i", f"{folder}/%04d.jpg", "-vf",
                        f"{scale},split[a][b];[a]palettegen=max_colors=128:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
                        args.out], check=True)
    print(f"{frame} frames, {Path(args.out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
