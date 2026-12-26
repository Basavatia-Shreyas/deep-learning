"""Flashcards for checking the Kazi transcripts. Standard library only; runs on this computer only.

    python3 src/sunoasr/data/kazi_cards.py          # http://localhost:8790
"""

import argparse
import csv
import errno
import json
import os
import re
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PAGE = Path(__file__).with_name("kazi_cards.html")
CLIPS = REPO / "data/raw/kazi/clips"


class Deck:
    def __init__(self, sheets: Path):
        self.sheets, self.lock = sheets, threading.Lock()
        self.cards = json.loads((sheets / "_cards.json").read_text(encoding="utf-8"))
        self.by_id = {c["id"]: c for c in self.cards}

    def read(self, session: str) -> list[dict]:
        with open(self.sheets / f"{session}.tsv", encoding="utf-8-sig", newline="") as fh:
            return list(csv.DictReader(fh, delimiter="\t"))

    def state(self) -> list[dict]:
        with self.lock:
            sheets = {s: self.read(s) for s in {c["session"] for c in self.cards}}
            log = self.sheets / "_log.jsonl"
            answered = {}
            for x in log.read_text(encoding="utf-8").splitlines() if log.exists() else []:
                x = json.loads(x)
                answered[x["id"]] = x["time"]
        out = []
        for c in self.cards:
            rows = sheets[c["session"]]
            r = rows[c["row"]]
            near = lambda i: ({"speaker": rows[i]["speaker"], "text": rows[i]["text"]}
                              if 0 <= i < len(rows) else None)
            out.append({**c, "text": r["text"], "checked": (r["checked"].strip().lower()
                                    if answered.get(c["id"], "~") > c.get("recheck", "") else ""),
                        "google": r["google_differs"], "before": near(c["row"] - 1),
                        "after": near(c["row"] + 1)})
        return out

    def save(self, card_id: str, mark: str, text: str) -> None:
        c = self.by_id[card_id]
        text = " ".join(text.split())
        if mark not in ("y", "x", "") or (mark == "y" and not text):
            raise ValueError("bad answer")
        with self.lock:
            rows = self.read(c["session"])
            r = rows[c["row"]]
            if int(r["row"]) != c["row"]:
                raise ValueError("sheet rows were moved")
            before = {"text": r["text"], "checked": r["checked"]}
            r["checked"] = mark
            if mark == "y":
                r["text"] = text
            with open(self.sheets / "_log.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "id": card_id,
                                     "before": before,
                                     "after": {"text": r["text"], "checked": mark}}) + "\n")
            path = self.sheets / f"{c['session']}.tsv"
            tmp = path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, list(r), delimiter="\t")
                w.writeheader()
                w.writerows(rows)
            os.replace(tmp, path)


def handler(deck: Deck, port: int):
    hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}

    class H(BaseHTTPRequestHandler):
        def send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get("Host") not in hosts:
                return self.send(403, b"", "text/plain")
            clip = re.fullmatch(r"/clip/(D[\w-]+?)(_context)?", self.path)
            if self.path == "/":
                self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/cards":
                self.send(200, json.dumps(deck.state()).encode(), "application/json")
            elif clip and clip[1] in deck.by_id:
                self.send(200, (CLIPS / f"{clip[1]}{clip[2] or ''}.flac").read_bytes(), "audio/flac")
            else:
                self.send(404, b"", "text/plain")

        def do_POST(self):
            # the JSON type and Host checks stop other web pages from writing here
            if (self.headers.get("Host") not in hosts or self.path != "/save"
                    or self.headers.get("Content-Type") != "application/json"):
                return self.send(403, b"", "text/plain")
            try:
                d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                deck.save(d["id"], d["checked"], d["text"])
            except (KeyError, ValueError, OSError) as e:
                return self.send(400, str(e).encode(), "text/plain")
            self.send(200, b"{}", "application/json")

        def log_message(self, *a):
            pass

    return H


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--sheets", type=Path, default=REPO / "data/testset/kazi_to_check")
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    url = f"http://localhost:{a.port}"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", a.port), handler(Deck(a.sheets), a.port))
    except OSError as e:
        if e.errno != errno.EADDRINUSE:
            raise
        try:
            ours = b"<title>Kazi flashcards</title>" in urllib.request.urlopen(url, timeout=5).read()
        except OSError:
            ours = False
        if not ours:
            raise SystemExit(f"Another program is using port {a.port}. Try: --port {a.port + 1}")
        print(f"The flashcards are already running: {url}")
        if not a.no_open:
            webbrowser.open(url)
        raise SystemExit(0)
    print(f"Flashcards: http://localhost:{a.port}   (Ctrl+C to stop; answers are already saved)",
          flush=True)
    if not a.no_open:
        webbrowser.open(f"http://localhost:{a.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
