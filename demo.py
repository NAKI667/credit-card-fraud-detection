"""Generate a standalone synthetic review desk or serve it on loopback."""

import argparse
import base64
import html
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from ranking import risk_order


def transactions():
    # Minute since 18:00, amount (TRY), new device, recent attempts, new merchant.
    sample = [
        (8, 540, 0, 1, 0), (19, 2250, 1, 2, 0), (32, 8400, 1, 5, 1),
        (43, 350, 0, 2, 0), (56, 1500, 0, 1, 1), (63, 7100, 1, 4, 1),
        (79, 2550, 0, 3, 0), (91, 740, 1, 1, 1), (103, 1290, 0, 2, 1),
        (115, 670, 0, 1, 0), (127, 8640, 1, 6, 1), (141, 3700, 1, 4, 0),
        (153, 945, 0, 1, 1), (168, 4100, 1, 5, 1), (176, 2150, 0, 3, 1),
        (193, 1890, 1, 2, 1), (204, 730, 0, 2, 0), (217, 8410, 1, 5, 1),
        (228, 3500, 0, 4, 1), (244, 4780, 1, 1, 0), (255, 14500, 1, 4, 1),
        (266, 1790, 0, 1, 0), (278, 6300, 1, 3, 0), (293, 745, 0, 2, 1),
        (301, 1850, 0, 4, 0), (313, 2460, 1, 3, 1), (327, 9250, 1, 5, 1),
        (338, 3800, 0, 3, 0), (347, 1940, 1, 2, 0), (353, 950, 0, 2, 0),
    ]
    rows = []
    for n, (minute, price, device, attempts, merchant) in enumerate(sample):
        factors = [min(30, price // 300), 25 * device, 6 * (attempts - 1), 15 * merchant]
        rows.append(dict(id=f"TX–{7316 + n * 13}", time=f"{18 + minute // 60}:{minute % 60:02}",
                         x=minute / 360, price=price, category=n % 10, attempts=attempts,
                         factors=factors, score=sum(factors)))
    return [dict(rows[pos], i=i) for i, pos in enumerate(risk_order([r["score"] for r in rows]))]


def render():
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    data = json.dumps(transactions(), separators=(",", ":"))
    root = Path(__file__).resolve().parent
    portrait = base64.b64encode((root / "naki-01.jpg").read_bytes()).decode("ascii")
    story = (root / "story.html").read_text(encoding="utf-8")
    story = story.replace("__PORTRAIT__", portrait).replace("__TRANSACTIONS__", data)
    bridge = (root / "bridge.js").read_text(encoding="utf-8")
    # Keep the story isolated from the desk's layout and scripting scope.
    embedded = html.escape(story, quote=True).replace("const items=", "const items = ")
    return (template.replace("__TRANSACTIONS__", data)
            .replace("__STORY__", embedded)
            .replace("__BRIDGE__", bridge).encode("utf-8"))


def serve(page, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--port", type=int, default=8771)
    args = parser.parse_args()
    if args.export:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        args.export.write_bytes(render())
    else:
        serve(render(), args.port)
