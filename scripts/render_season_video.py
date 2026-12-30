"""Render the latest-season animation to site/media/most-average-season.mp4."""
from __future__ import annotations

import base64
import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import websocket

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site" / "media" / "most-average-season.mp4"
FRAMES = ROOT / "site" / "media" / "_frames"
PAGE = "http://127.0.0.1:8765/site/season.html?export=1"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
PORT = 9333
FPS = 30


class Cdp:
    def __init__(self, url: str):
        self.ws = websocket.create_connection(url, timeout=60)
        self.n = 0

    def call(self, method: str, params: dict | None = None, session: str | None = None):
        self.n += 1
        message = {"id": self.n, "method": method, "params": params or {}}
        if session:
            message["sessionId"] = session
        self.ws.send(json.dumps(message))
        while True:
            reply = json.loads(self.ws.recv())
            if reply.get("id") == self.n:
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                return reply.get("result", {})


def browser_ws() -> str:
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/version", timeout=5) as response:
        return json.load(response)["webSocketDebuggerUrl"]


def main() -> None:
    chrome = subprocess.Popen(
        [
            str(CHROME),
            "--headless=new",
            "--disable-gpu",
            f"--remote-debugging-port={PORT}",
            f"--user-data-dir={ROOT / 'site' / 'media' / '_chrome'}",
            PAGE,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                socket = browser_ws()
                break
            except Exception:
                time.sleep(0.3)
        else:
            raise RuntimeError("Chrome did not open a debugging port")
        cdp = Cdp(socket)
        target = cdp.call("Target.getTargets")["targetInfos"]
        page = next(item for item in target if item.get("type") == "page")
        session = cdp.call("Target.attachToTarget", {"targetId": page["targetId"], "flatten": True})["sessionId"]
        cdp.call("Page.enable", session=session)
        cdp.call("Runtime.enable", session=session)
        ready = False
        for _ in range(80):
            result = cdp.call(
                "Runtime.evaluate",
                {"expression": "window.exportReady === true", "returnByValue": True},
                session=session,
            )
            if result.get("result", {}).get("value"):
                ready = True
                break
            time.sleep(0.25)
        if not ready:
            raise RuntimeError("Season page did not finish loading")
        duration = cdp.call(
            "Runtime.evaluate",
            {"expression": "axisStory.DURATION", "returnByValue": True},
            session=session,
        )["result"]["value"]
        FRAMES.mkdir(parents=True, exist_ok=True)
        count = int(duration / 1000 * FPS) + 1
        for index in range(count):
            ms = min(duration, index * 1000 / FPS)
            cdp.call(
                "Runtime.evaluate",
                {"expression": f"window.seasonView.view.seek({ms})", "returnByValue": True},
                session=session,
            )
            encoded = cdp.call(
                "Runtime.evaluate",
                {"expression": "document.getElementById('chart').toDataURL('image/png')", "returnByValue": True},
                session=session,
            )["result"]["value"]
            (FRAMES / f"frame_{index:04d}.png").write_bytes(base64.b64decode(encoded.split(",", 1)[1]))
            if index % 30 == 0:
                print("frame", index, "of", count, flush=True)
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg is not on PATH")
        subprocess.run(
            [
                ffmpeg, "-y", "-framerate", str(FPS),
                "-i", str(FRAMES / "frame_%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(OUT),
            ],
            check=True,
        )
        print("wrote", OUT, OUT.stat().st_size)
    finally:
        chrome.terminate()


if __name__ == "__main__":
    main()
