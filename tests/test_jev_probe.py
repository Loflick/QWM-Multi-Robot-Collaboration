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
    assert hold["balanced"] == 0.5 and room["balanced"] == 1.0  # holding: one of two right for yes and for no
    assert hold["auc"] == 0.75 and room["auc"] == 1.0  # holding: of the 4 pairs of a yes clip and a no clip, 0.3 against 0.6 is the wrong way
    assert jev_probe.auc(np.array([0.5, 0.5, 0.2]), np.array([True, False, False])) == 0.75 and jev_probe.auc(np.array([0.5]), np.array([True])) is None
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


# ---- the follow-up: crop view, loud marks, half cut, place questions -------------------------

DARK = (25, 25, 25)  # the colours "robot" and "held_rim" of qwm/camera.py


def picture(png: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def test_place_truths():
    rec = make_record()
    full = {"at_wall": "no", "crate_room_blue": "left", "crate_room_orange": "left", "crate_room_green": "right",
            "crossed": "no", "nearest": "orange", "half": "upper", "far_move": "yes"}
    assert jev_probe.place_truths(rec, 0, [0, 20], "full") == full  # the robot goes 4 m up the left room with crate 1
    one = jev_probe.place_truths(rec, 0, [20], "full")
    assert one == {k: v for k, v in full.items() if k not in ("crossed", "far_move")}
    assert jev_probe.place_truths(rec, 0, [20], "crop") == {"at_wall": "no"}
    assert "far_move" not in jev_probe.place_truths(rec, 0, [10, 20], "full")  # 2.0 m is at the limit
    assert jev_probe.place_truths(rec, 0, [15, 20], "full")["far_move"] == "no"  # 1.0 m
    assert "half" not in jev_probe.place_truths(rec, 0, [10], "full")  # y = 0
    rec["robot"][2, 20, :2] = (0.4, 2.0)  # 0.05 m from the wall face at x = 0.1
    assert jev_probe.place_truths(rec, 2, [20], "crop") == {"at_wall": "yes"}
    rec["robot"][2, 20, :2] = (0.6, 2.0)  # 0.25 m: between the limits
    assert jev_probe.place_truths(rec, 2, [20], "crop") == {}
    rec["robot"][2, 20, :2] = (-1.0, 2.0)
    assert jev_probe.place_truths(rec, 2, [0, 20], "full")["crossed"] == "yes"  # from x = 1.5 to x = -1.0
    rec["crates"][2, 20, 0] = (0.3, 0.0)  # in the door
    assert "crate_room_blue" not in jev_probe.place_truths(rec, 2, [20], "full")
    rec["crates"][2, 20] = [(-1.0, 1.0), (-1.0, 2.8), (4.0, -4.0)]  # 1.0 m and 0.8 m from the robot
    assert "nearest" not in jev_probe.place_truths(rec, 2, [20], "full")


def test_place_questions_cover_the_truths():
    rec = make_record()
    qs = jev_probe.place_questions(3, 9.0)
    assert set(jev_probe.place_truths(rec, 0, [0, 20], "full")) == set(qs)
    assert list(qs["nearest"]["criteria"]) == ["blue", "orange", "green"]
    two = jev_probe.place_questions(2, 9.0)
    assert "crate_room_green" not in two and list(two["nearest"]["criteria"]) == ["blue", "orange"]
    assert all(q["instructions"].startswith(jev_probe.LEGEND) for q in qs.values())
    assert all(q["instructions"].startswith(jev_probe.LOUD_LEGEND) for q in jev_probe.place_questions(3, 9.0, loud=True).values())


def test_half_cut_and_loud_questions():
    rec = make_record()
    assert jev_probe.frame_index(rec, 0, 1, "end", 5, "half") == [10]
    assert jev_probe.frame_index(rec, 0, 2, "end", 5, "half") == [5, 10]
    assert jev_probe.frame_index(rec, 0, 1, "end", 5) == [20]
    plain, loud = jev_probe.questions(3, 1, True, 9.0), jev_probe.questions(3, 1, True, 9.0, loud=True)
    assert plain == jev_probe.questions(3, 1, True, 9.0, loud=False) and set(plain) == set(loud)
    assert "thick dark rim" in loud["holding"]["criteria"]["true"] and "thick" not in plain["holding"]["criteria"]["true"]
    assert "2 bays have a dark square frame" in loud["in_bays"]["criteria"]["2"] and "frame" not in plain["in_bays"]["criteria"]["2"]


def test_loud_marks_and_crop_pictures():
    from qwm.camera import SceneSpec

    rec = make_record()
    spec = SceneSpec.from_record(rec)
    plain = picture(jev_probe.draw_pngs(rec, spec, 0, [20], 280)[0])
    loud = picture(jev_probe.draw_pngs(rec, spec, 0, [20], 280, loud=True)[0])
    dark = [int((pic == DARK).all(axis=-1).sum()) for pic in (plain, loud)]
    assert plain.shape == loud.shape == (280, 280, 3) and dark[1] > 2 * dark[0]  # a thick rim and two square frames
    none = picture(jev_probe.draw_pngs(rec, spec, 2, [20], 280, loud=True)[0])  # scene 2: no held crate, no full bay
    assert (none == picture(jev_probe.draw_pngs(rec, spec, 2, [20], 280)[0])).all()
    rec["robot"][2, 20, :2] = (4.4, -4.4)  # at the floor corner: the window must stay inside the source picture
    for scene in (0, 2):
        crop = picture(jev_probe.draw_pngs(rec, spec, scene, [20], 280, view="crop", crop_m=3.0)[0])
        assert crop.shape == (280, 280, 3) and tuple(crop[140, 140]) == DARK  # the robot is at the centre
    corner = picture(jev_probe.draw_pngs(rec, spec, 2, [20], 280, view="crop", crop_m=3.0)[0])
    assert tuple(corner[270, 270]) == (42, 42, 42)  # outside the floor: 1.4 m right of and below the robot


def test_crop_loud_half_request(work, server):
    assert probe(work, server, "--send", "--frames", "1", "--view", "crop", "--crop-m", "3", "--marks", "loud", "--cut", "half") == 0
    clips = saved_clips(work)
    assert [c["setting_name"] for c in clips] == ["f1_end_e5_p280_crop3_half_loud"] * 2
    assert clips[0]["setting"]["view"] == "crop" and clips[0]["setting"]["cut"] == "half" and clips[0]["setting"]["marks"] == "loud"
    for clip, sent in zip(clips, server.requests):
        body = sent["body"]
        assert list(body["questions"]) == ["holding"] == list(clip["truth"])
        assert body["questions"]["holding"]["instructions"].startswith(jev_probe.LOUD_LEGEND)
        assert "square of 3 m round the robot" in body["state"]["description"]
        (asset,) = body["assets"].values()
        assert picture(base64.b64decode(asset["data_base64"])).shape == (280, 280, 3)
    by_scene = {c["scene"]: c for c in clips}
    assert by_scene[0]["index"] == [10] and by_scene[0]["truth"] == {"holding": "yes"}


def test_half_cut_drops_the_end_question_and_places_set(work, server):
    assert probe(work, server, "--send", "--frames", "1", "--cut", "half") == 0
    assert all(set(r["body"]["questions"]) == {"holding", "room", "in_bays"} for r in server.requests)
    server.requests.clear()
    assert probe(work, server, "--send", "--mode", "spread", "--set", "places") == 0
    clips = [c for c in saved_clips(work) if c["setting_name"] == "f4_spread_e5_p280_places"]
    assert len(clips) == 2 and len(server.requests) == 2
    for clip, sent in zip(clips, server.requests):
        assert set(sent["body"]["questions"]) == set(clip["truth"]) <= set(jev_probe.place_questions(3, 9.0))
        assert "crossed" in clip["truth"] and "holding" not in clip["truth"]
    assert {r["question"] for r in jev_probe.report(work / "out")["scores"] if r["setting"].endswith("_places")} >= {"at_wall", "crossed", "half"}


@pytest.mark.parametrize("extra", [("--crop-m", "0"), ("--crop-m", "-1"), ("--crop-m", "0.5", "--pixels", "560")])
def test_bad_crop_is_refused(work, server, capsys, extra):
    assert probe(work, server, "--send", "--view", "crop", *extra) == 2
    assert server.requests == [] and "Nothing was drawn or sent" in capsys.readouterr().err


def test_a_clip_with_no_clear_question_is_not_sent(work, server, capsys):
    rec = make_record()
    rec["robot"][[0, 2], 20, :2] = (0.6, 2.0)  # both failed scenes: 0.25 m from the wall, between the limits of at_wall
    np.savez(work / "record.npz", **rec)
    assert probe(work, server, "--send", "--frames", "1", "--view", "crop", "--set", "places") == 0
    assert len(server.requests) == 1 and len(saved_clips(work)) == 1  # only the solved scene has a question
    assert "no question has a clear answer" in capsys.readouterr().out



PURPLE = (142, 68, 173)  # the colour "mover" of qwm/camera.py, used for the trail


def test_trail_picture_and_truths():
    from qwm.camera import SceneSpec

    rec = make_record()
    spec = SceneSpec.from_record(rec)

    def purple(png: bytes) -> int:
        return int((picture(png) == PURPLE).all(axis=-1).sum())

    assert purple(jev_probe.draw_pngs(rec, spec, 0, [20], 280)[0]) == 0
    early, late = (purple(png) for png in jev_probe.draw_pngs(rec, spec, 0, [5, 20], 280, trail=True))
    assert 0 < early < late  # the path of a frame ends at the robot of that frame: 1 m, then 4 m
    still = jev_probe.draw_pngs(rec, spec, 1, [0], 280, trail=True)[0]  # frame 0: no path yet, only the start ring under the robot
    assert picture(still).shape == (280, 280, 3)
    shown = picture(jev_probe.draw_pngs(rec, spec, 0, [20], 280, trail=True)[0])
    col, row = round((-2.0 + 4.75) / 9.5 * 280), round((4.75 - 0.0) / 9.5 * 280)  # the path passes (-2, 0)
    assert tuple(shown[row, col]) == PURPLE
    assert jev_probe.place_truths(rec, 0, [20], "full", trail=True) == jev_probe.place_truths(rec, 0, [0, 20], "full")
    assert jev_probe.place_truths(rec, 0, [10, 20], "full", trail=True)["far_move"] == "yes"  # from frame 0, not from frame 10
    qs = jev_probe.place_questions(3, 9.0, trail=True)
    assert set(qs) == set(jev_probe.place_questions(3, 9.0)) and "purple ring" in qs["crossed"]["criteria"]["true"]
    assert all(jev_probe.TRAIL_NOTE in q["instructions"] for q in qs.values())


def test_trail_request(work, server):
    assert probe(work, server, "--send", "--frames", "1", "--set", "places", "--trail") == 0
    clips = saved_clips(work)
    assert [c["setting_name"] for c in clips] == ["f1_end_e5_p280_places_trail"] * 2 and clips[0]["setting"]["trail"] is True
    for clip, sent in zip(clips, server.requests):
        assert {"crossed", "far_move"} <= set(clip["truth"]) == set(sent["body"]["questions"])  # path questions with one frame
        assert "start of its path" in sent["body"]["questions"]["crossed"]["instructions"]


def test_failure_questions_and_truths():
    import deliver_labels

    assert tuple(jev_probe.FAILURE_CRITERIA) == deliver_labels.LABELS
    rec = make_record()
    truth = jev_probe.failure_truths(rec, 0)  # 21 steps with no contact: no written test holds
    assert truth == {"label": "none", "is_stuck": "no", "is_knocks_out": "no", "is_fumbles": "no"}
    rec["crates"][2, :10, 0] = BAYS[0]  # scene 2: crate 0 lies in its bay and is outside from step 10
    assert jev_probe.failure_truths(rec, 2) == {"label": "knocks_out", "is_stuck": "no", "is_knocks_out": "yes", "is_fumbles": "no"}
    for frames, trail, words in ((4, False, "The 4 frames are spread"), (1, False, "the end of the attempt"), (1, True, jev_probe.TRAIL_NOTE)):
        qs = jev_probe.failure_questions(frames, trail)
        assert set(qs) == set(truth) and list(qs["label"]["criteria"]) == list(deliver_labels.LABELS)
        assert all(words in q["instructions"] and jev_probe.FAILURE_NOTE in q["instructions"] for q in qs.values())
        assert all(q["criteria"]["true"] and q["criteria"]["false"] for k, q in qs.items() if k != "label")
    assert jev_probe.choose_failed(rec["success"], 9, 0) == [0, 2] and len(jev_probe.choose_failed(rec["success"], 1, 0)) == 1
    with pytest.raises(jev_probe.ProbeError, match="no failed scene"):
        jev_probe.choose_failed(np.ones(4, dtype=bool), 2, 0)


def test_failure_request_takes_the_failed_scenes_only(work, server):
    assert probe(work, server, "--send", "--set", "failure", "--mode", "spread", "--clips", "40") == 0
    clips = saved_clips(work)
    assert [c["scene"] for c in clips] == [0, 2] and [c["setting_name"] for c in clips] == ["f4_spread_e5_p280_failure"] * 2
    for clip, sent in zip(clips, server.requests):
        assert set(sent["body"]["questions"]) == set(clip["truth"]) == {"label", "is_stuck", "is_knocks_out", "is_fumbles"}
        assert len(sent["body"]["state"]["frames"]) == 4
    rows = {r["question"]: r for r in jev_probe.report(work / "out")["scores"]}
    assert rows["label"]["n"] == 2 and rows["label"]["accuracy"] == 0.0  # the fake server picks the first option, the truth is "none"


@pytest.mark.parametrize("extra", [("--view", "crop"), ("--cut", "half"), ("--marks", "loud")])
def test_failure_set_refuses_another_view(work, server, capsys, extra):
    assert probe(work, server, "--send", "--set", "failure", *extra) == 2
    assert server.requests == [] and "Nothing was drawn or sent" in capsys.readouterr().err


def test_decision_request_shape_and_saved_form():
    pngs = [b"first picture", b"second picture"]
    qs = {"label": {"type": "choice", "instructions": "What?", "criteria": {"a": "A.", "b": "B."}},
          "is_a": {"type": "noul", "instructions": "Is it A?", "criteria": {"true": "Yes.", "false": "No."}},
          "bare": {"type": "noul", "instructions": "Is it?"}}
    body = jev_probe.build_request("gemini-decision-2", pngs, [2.5, 0.0], qs, " Note.", "gemini", "low")
    assert set(body) == {"model", "input", "questions"} and body["model"] == "gemini-decision-2"
    kinds = [b["type"] for b in body["input"]]
    assert kinds == ["text", "text", "image", "text", "image"]
    assert body["input"][0]["text"].endswith("The last frame is now. Note.")
    assert body["input"][1]["text"] == "\nFrame 1 of 2, 2.5 seconds ago:" and body["input"][3]["text"] == "\nFrame 2 of 2, 0 seconds ago:"
    image = body["input"][2]
    assert base64.b64decode(image["data"]) == pngs[0] and image["mime_type"] == "image/png" and image["resolution"] == "low"
    assert body["questions"]["is_a"]["criteria"] == {"true_description": "Yes.", "false_description": "No."}
    assert body["questions"]["label"] == qs["label"] and body["questions"]["bare"] == qs["bare"]
    assert qs["is_a"]["criteria"] == {"true": "Yes.", "false": "No."}  # the questions of the caller stay as they are
    plain = jev_probe.build_request("gemini-decision-2", pngs, [2.5, 0.0], qs, "", "gemini")
    assert "resolution" not in plain["input"][2]
    saved = jev_probe.without_images(body)
    assert all(b["data"].startswith("sha256:") for b in saved["input"] if b["type"] == "image")
    assert body["input"][2]["data"] == image["data"] and "first picture" not in json.dumps(saved)


def test_decision_service_headers_cost_and_checks():
    service = jev_probe.SERVICES["gemini"]
    head = jev_probe.headers("secret", "gemini")
    assert head["x-goog-api-key"] == "secret" and "Authorization" not in head
    assert "Authorization" in jev_probe.headers("secret")
    tokens, usd = jev_probe.call_cost({"usage": {"total_input_tokens": 2_000_000, "total_output_tokens": 0}}, service.usd_per_input_token)
    assert tokens == 2_000_000 and usd == pytest.approx(0.2)
    assert jev_probe.call_cost({"usage": {"input_tokens": 1_000_000}})[1] == pytest.approx(0.042)
    assert jev_probe.call_cost({"error": {"code": "safety"}}, service.usd_per_input_token) == (0, 0.0)
    assert service.key_var in jev_probe.check_text(service, 401) and jev_probe.KEY_VAR in jev_probe.check_text(jev_probe.SERVICES["typesafe"], 401)
    answer = {"type": "choice", "choice": "a", "probabilities": {"a": 0.7, "b": 0.3}, "confidence": 0.7}
    assert jev_probe.score_answer("choice", answer, "b") == {"pick": "a", "conf": 0.7, "p_true": 0.3, "correct": False}
    assert jev_probe.score_answer("noul", {"type": "noul", "noul": 1.0, "confidence": 1.0}, "yes")["correct"]


def test_resolution_needs_the_decision_service(tmp_path, capsys):
    code = jev_probe.main(["--record", str(tmp_path / "none.npz"), "--out", str(tmp_path / "out"), "--resolution", "low"])
    assert code == 2 and "Nothing was drawn or sent" in capsys.readouterr().err
