"""JSON API: a normal /query and a streamed one (Server-Sent Events)."""

import json
import threading
import urllib.request

from core.api import serve
from tests.fakes import FakeLLM
from tests.test_core_engine import make_engine


def _post(port, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/query", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=30)


def test_query_plain_and_streamed(tmp_path):
    e = make_engine(tmp_path, FakeLLM(answers=["TCP retransmits lost packets [1]."] * 2))
    server = serve(e, port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        plain = json.loads(_post(port, {"question": "Does TCP retransmit lost packets?"}).read())
        assert plain["mode"] == "llm" and plain["citations"]

        resp = _post(port, {"question": "Does TCP retransmit lost packets?", "stream": True})
        assert resp.headers["Content-Type"].startswith("text/event-stream")
        events = []
        for block in resp.read().decode("utf-8").split("\n\n"):
            if block.strip():
                name = block.split("\n")[0].removeprefix("event: ")
                data = json.loads(block.split("\n", 1)[1].removeprefix("data: "))
                events.append((name, data))
        names = [n for n, _ in events]
        assert "stage" in names and "token" in names and names[-1] == "done"
        assert names.index("token") < names.index("done")
        tokens = "".join(d["text"] for n, d in events if n == "token")
        assert "retransmits" in tokens and events[-1][1]["mode"] == "llm"

        bad = None
        try:
            _post(port, {"question": "x", "web": True})
        except urllib.error.HTTPError as exc:
            bad = exc.code
        assert bad == 400   # no Tavily key in tests
    finally:
        server.shutdown()
