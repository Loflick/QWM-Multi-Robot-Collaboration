"""Tests of jev/workshop/jev_probe.py with a local fake server. No test sends a request to the vendor."""

from __future__ import annotations

import base64
import getpass
import io
import json
import os
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "jev", "workshop"))

import jev_probe  # noqa: E402

KEY = "sk-test-SECRET-7f3a91"
T = 21
BAYS = np.array([[-3.0, 3.0], [3.0, 3.0], [3.0, -3.0]])


def make_record() -> dict[str, np.ndarray]:
    """Four scenes. Scenes 0 and 2 fail, scenes 1 and 3 succeed. See test_truths for the answers."""
    robot = np.zeros((4, T, 3))
    crates = np.zeros((4, T, 3, 2))
    held = np.full((4, T), -1, dtype=np.int8)
    length = np.array([20, 12, 20, 12])
    for s in (0, 2):
        robot[s, :, 0] = -2.0 if s == 0 else 1.5
        robot[s, :, 1] = np.linspace(-2.0, 2.0, T)  # 0.2 m a frame
        crates[s] = BAYS + 0.0
        if s == 0:
            held[s] = 1
            crates[s, :, 1] = robot[s, :, :2]  # crate 1 rides on the robot, away from its bay
        else:
            crates[s] = BAYS * 0.5  # no crate in its bay
    for s in (1, 3):
        robot[s, :, :2] = (2.0, 1.0)
        crates[s] = BAYS
        robot[s, 13:, :2] = (-3.0, -3.0)  # after the end: the probe must use length, not the array end
        held[s, 13:] = 0
    return {
        "robot": robot, "crates": crates, "held": held, "bays": np.repeat(BAYS[None], 4, axis=0),
        "pillars": np.tile(np.array([[-3.5, -0.5], [3.5, 0.5]]), (4, 1, 1)), "length": length,
        "success": np.array([False, True, False, True]),
        "walls": np.array([[-0.1, 0.8, 0.1, 4.5], [-0.1, -4.5, 0.1, -0.8]]),
        "arena_half": np.float64(4.5), "crate_radius": np.float64(0.3), "bay_tol": np.float64(0.35),
        "pillar_radius": np.float64(0.3), "body_radius": np.float64(0.25), "body_reach": np.float64(0.5),
        "body_handle": np.array("grip"), "dt": np.float64(0.1),
    }


def fake_answer(body: dict, tokens: int = 1000) -> dict:
    answers = {}
    for q, v in body["questions"].items():
        if v["type"] == "noul":
            answers[q] = {"type": "noul", "noul": 0.9}
        else:
            first = next(iter(v["criteria"]))
            answers[q] = {"type": "choice", "choice": first, "confidence": 1.0,
                          "probabilities": {k: float(k == first) for k in v["criteria"]}}
    return {"model": "jev-1.14.0", "answers": answers, "usage": {"input_tokens": tokens, "output_tokens": 20}}


class FakeServer:
    """Answers each POST from `script` in order, then with a 200 built from the request."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.script: list[tuple] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                body = json.loads(raw)
                head = {k.lower(): v for k, v in self.headers.items()}  # urllib sends "Typesafe-danger-zone-images"; names are not case-sensitive
                fake.requests.append({"path": self.path, "headers": head, "body": body, "raw": raw})
                status, out, delay = fake.script.pop(0) if fake.script else (200, json.dumps(fake_answer(body)).encode(), 0.0)
                time.sleep(delay)
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the client gave up after its timeout

            def log_message(self, *args) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1/systemone"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


@pytest.fixture
def server():
    fake = FakeServer()
    yield fake
    fake.httpd.shutdown()
    fake.httpd.server_close()


@pytest.fixture
def work(tmp_path, monkeypatch):
    path = tmp_path / "record.npz"
    np.savez(path, **make_record())
    monkeypatch.setenv(jev_probe.KEY_VAR, KEY)
    return tmp_path


def probe(work, server, *extra: str) -> int:
    args = ["--record", str(work / "record.npz"), "--out", str(work / "out"), "--clips", "2", "--frames", "4",
            "--every", "5", "--url", server.url, "--retry-wait", "0.01", "--timeout", "2"]
    return jev_probe.main(args + list(extra))


def saved_clips(work) -> list[dict]:
    return [json.loads(p.read_text()) for p in jev_probe.clip_files(work / "out")]


def test_truths_and_clip_choice():
    rec = make_record()
    assert jev_probe.frame_index(rec, 0, 4, "end", 5) == [5, 10, 15, 20]
    assert jev_probe.truths(rec, 0, [5, 10, 15, 20]) == {"holding": "yes", "room": "left", "in_bays": "2", "all_delivered": "no", "moved": "yes"}
    index = jev_probe.frame_index(rec, 1, 4, "end", 5)
    assert index == [0, 2, 7, 12]
    assert jev_probe.truths(rec, 1, index) == {"holding": "no", "room": "right", "in_bays": "3", "all_delivered": "yes", "moved": "no"}
    assert jev_probe.truths(rec, 2, [20]) == {"holding": "no", "room": "right", "in_bays": "0", "all_delivered": "no"}
    assert jev_probe.truths(rec, 0, [17, 20])["moved"] == "yes" and jev_probe.truths(rec, 0, [19, 20])["moved"] == "no"  # 0.6 m and 0.2 m
    chosen = jev_probe.choose_clips(rec["success"], 2, seed=0)
    assert sorted(rec["success"][chosen]) == [False, True]
    assert jev_probe.choose_clips(np.ones(4, dtype=bool), 3, seed=1) == sorted(jev_probe.choose_clips(np.ones(4, dtype=bool), 3, seed=1))


def test_request_shape_and_headers(work, server):
    assert probe(work, server, "--send", "--clips", "1") == 0
    (req,) = server.requests
    assert req["path"] == "/v1/systemone"
    h = req["headers"]
    assert h["authorization"] == f"Bearer {KEY}"
    assert h["typesafe-danger-zone-images"] == "true"
    assert h["user-agent"] == jev_probe.USER_AGENT
    assert h["content-type"] == "application/json"
    body = req["body"]
    assert set(body) == {"model", "state", "questions", "assets"} and body["model"] == "jev-1.14.0"
    frames = body["state"]["frames"]
    assert [f["seconds_ago"] for f in frames] == [1.5, 1.0, 0.5, 0.0]
    assert sorted(f["frame"] for f in frames) == sorted(body["assets"])
    for asset in body["assets"].values():
        assert asset["type"] == "image" and asset["format"] == "png"
        img = Image.open(io.BytesIO(base64.b64decode(asset["data_base64"], validate=True)))
        assert img.format == "PNG" and img.size == (280, 280)
    types = {q: v["type"] for q, v in body["questions"].items()}
    assert types == {"holding": "noul", "room": "choice", "in_bays": "choice", "all_delivered": "noul", "moved": "noul"}
    assert list(body["questions"]["in_bays"]["criteria"]) == ["0", "1", "2", "3"]
    assert set(body["questions"]["holding"]["criteria"]) == {"true", "false"}
    text = json.dumps({**body, "assets": {}})
    for private in (str(work), getpass.getuser(), socket.gethostname(), HERE):
        assert private not in text
    (clip,) = saved_clips(work)
    assert clip["status"] == 200 and clip["attempts"] == 1
    assert all(a["data_base64"].startswith("sha256:") for a in clip["request"]["assets"].values())


def test_429_529_and_timeout_are_retried(work, server):
    server.script = [(429, b'{"detail": "slow down"}', 0.0), (529, b"{}", 0.0), (200, b"{}", 2.5)]
    assert probe(work, server, "--send", "--clips", "1", "--timeout", "0.5") == 0
    assert len(server.requests) == 4
    (clip,) = saved_clips(work)
    assert clip["attempts"] == 4 and clip["status"] == 200


def test_400_stops_with_message(work, server, capsys):
    server.script = [(400, b'{"detail": "bad frames field"}', 0.0)]
    assert probe(work, server, "--send") == 1
    err = capsys.readouterr().err
    assert "400" in err and "bad frames field" in err and "build_request" in err
    assert len(server.requests) == 1 and saved_clips(work) == []


def test_retries_end_after_five(work, server, capsys):
    server.script = [(429, b"{}", 0.0)] * 10
    assert probe(work, server, "--send", "--clips", "1") == 1
    assert len(server.requests) == 6 and "6 times" in capsys.readouterr().err


def test_resume_sends_nothing_for_a_done_clip(work, server):
    assert probe(work, server, "--send") == 0
    assert len(server.requests) == 2
    assert probe(work, server, "--send") == 0
    assert len(server.requests) == 2 and len(saved_clips(work)) == 2


def test_budget_guards(work, server):
    assert probe(work, server, "--send", "--max-calls", "1") == 3
    assert len(server.requests) == 1 and len(saved_clips(work)) == 1
    # One call costs 1000 tokens * $0.042 / 1e6 = $0.000042. The saved clip counts toward the spend.
    assert probe(work, server, "--send", "--max-usd", "0.00005") == 3
    assert len(server.requests) == 1


def test_report_numbers(tmp_path):
    qs = jev_probe.questions(3, 1, True, 9.0)
    rows = [  # holding truth, noul p, room truth, left p, tokens, latency
        ("yes", 0.9, "left", 0.8, 100, 1.0),
        ("yes", 0.3, "left", 0.55, 200, 2.0),
        ("no", 0.2, "right", 0.3, 300, 3.0),
        ("no", 0.6, "right", 0.45, 400, 4.0),
    ]
    for i, (h, p, r, left, tok, lat) in enumerate(rows):
        answers = {"holding": {"type": "noul", "noul": p},
                   "room": {"type": "choice", "choice": "left" if left > 0.5 else "right", "probabilities": {"left": left, "right": 1 - left}}}
        clip = {"setting_name": "f1", "truth": {"holding": h, "room": r}, "request": {"questions": qs}, "latency_s": lat,
                "response": {"model": "jev-1.14.0", "answers": answers, "usage": {"input_tokens": tok}}}
        jev_probe.write_text(tmp_path / "f1" / f"clip{i:05d}.json", json.dumps(clip), KEY)
    bad = {"setting_name": "f1", "truth": {"holding": "no", "room": "left"}, "request": {"questions": qs}, "latency_s": 5.0,
           "response": {"unparsed": "<html>"}}
    jev_probe.write_text(tmp_path / "f1" / "clip00009.json", json.dumps(bad), KEY)
    rep = jev_probe.report(tmp_path)
    scores = {r["question"]: r for r in rep["scores"]}
    hold, room = scores["holding"], scores["room"]
    assert (hold["n"], hold["bad_answers"], room["n"], room["bad_answers"]) == (4, 1, 4, 1)
    assert hold["accuracy"] == 0.5 and hold["majority"] == 0.5
    assert hold["ece"] == pytest.approx((0.1 + 0.7 + 0.2 + 0.6) / 4)  # one answer in each bin
    assert hold["mean_p_true"] == pytest.approx((0.9 + 0.3 + 0.8 + 0.4) / 4)
    assert room["accuracy"] == 1.0
    assert room["ece"] == pytest.approx(0.5 * 0.45 + 0.25 * 0.2 + 0.25 * 0.3)  # bin 5 holds two answers of 0.55
    assert room["mean_p_true"] == pytest.approx(0.65)
    assert rep["input_tokens"] == [100, 200, 300, 400, 0] and rep["cost_usd"] == pytest.approx(1000 * 0.042e-6)
    assert rep["latency_s"]["median"] == 3.0 and rep["latency_s"]["p95"] == pytest.approx(4.8)
    assert rep["models"] == ["jev-1.14.0"]
    assert jev_probe.ece([0.75] * 4, [True, True, True, False]) == 0.0


def test_dry_run_and_missing_send_send_nothing(work, server, monkeypatch, capsys):
    assert probe(work, server, "--dry-run") == 0
    folder = work / "out" / "dry_run" / "f4_end_e5_p280"
    assert len(list(folder.glob("*.png"))) == 8 and len(list(folder.glob("*.request.json"))) == 2
    req = json.loads(next(folder.glob("*.request.json")).read_text())
    assert all(a["data_base64"].startswith("sha256:") for a in req["request"]["assets"].values())
    assert probe(work, server) == 2
    assert "--send" in capsys.readouterr().out
    monkeypatch.delenv(jev_probe.KEY_VAR)
    assert probe(work, server, "--send") == 2
    assert jev_probe.KEY_VAR in capsys.readouterr().out
    assert server.requests == [] and saved_clips(work) == []


def test_key_is_in_no_output(work, server, capsys):
    assert probe(work, server, "--send") == 0
    assert probe(work, server, "--dry-run") == 0
    assert probe(work, server, "--report-only") == 0
    files = [p for p in (work / "out").rglob("*") if p.is_file()]
    assert len(files) > 10
    assert all(KEY.encode() not in p.read_bytes() for p in files)
    out = capsys.readouterr()
    assert KEY not in out.out and KEY not in out.err
    with pytest.raises(RuntimeError, match="API key"):
        jev_probe.write_text(work / "x.json", f"leak {KEY}", KEY)


@pytest.mark.parametrize("pixels", ["224", "1600"])
def test_size_outside_the_api_limits_is_refused(work, server, capsys, pixels):
    assert probe(work, server, "--send", "--pixels", pixels) == 2
    assert "--pixels must be 280 to 1568" in capsys.readouterr().err
    assert server.requests == [] and not (work / "out").exists()
