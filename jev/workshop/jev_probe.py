"""Ask the hosted Jev model of TypeSafe questions about our camera pictures. Design: jev/design/JEV_PROBE.md.

Usage: PYTHONPATH=. python jev/workshop/jev_probe.py --record <deliver record npz> --out <folder> [--dry-run | --send]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from qwm.camera import Camera, SceneSpec, clip_index, gather_frames, render_clip
from qwm.workshop_tasks.deliver import TASK as DELIVER

URL = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-1.14.0"
USD_PER_INPUT_TOKEN = 0.042 / 1e6  # models page, 2026-12-13; output tokens are free
USER_AGENT = "jev-probe/1"
KEY_VAR = "TYPESAFE_API_KEY"
MIN_PIXELS, MAX_PIXELS = 280, 1568  # images page: each side 280 to 1568 px
RETRY_STATUS = (429, 529)
MAX_RETRIES = 5
MOVE_M = 0.5
DRY_RUN_CLIPS = 3
RECORD_KEYS = ("robot", "crates", "held", "bays", "pillars", "length", "success", "walls", "dt",
               "arena_half", "crate_radius", "bay_tol", "pillar_radius", "body_radius", "body_reach", "body_handle")
LEGEND = ("The picture is a top-down view of a workshop. The robot is the dark disc with a nose line. "
          "A crate is a coloured disc. A bay is a ring of the same colour as its crate. "
          "A held crate has a dark rim. A grey bar is a wall.")
CHECKS = {
    400: "Check the request shape in build_request and the image sizes (JEV_PROBE.md section 2).",
    401: f"Check that {KEY_VAR} holds a valid key.",
    403: f"Check that the key in {KEY_VAR} may use images and the model {MODEL}.",
    413: "The body is over 32 MiB. Use fewer frames or fewer pixels.",
    415: "Check the Content-Type header in send_once.",
    422: "The body failed validation. Check the open parts O1, O2, and O6 of JEV_PROBE.md in build_request and questions.",
}


class ProbeError(Exception):
    """A stop with a message for the user. Code 2: bad input, nothing sent. Code 1: a refused request or no connection."""

    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.code = code


class BudgetStop(Exception):
    """A stop because --max-calls or --max-usd is reached."""


# ---- record and clips ------------------------------------------------------------------------


def load_record(path: str) -> dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as data:
            record = {k: data[k] for k in data.files}
    except (OSError, ValueError) as err:
        raise ProbeError(f"Cannot read the record {path}: {err}. Nothing was sent. Pass the npz that record_scenes.py wrote.", 2) from err
    missing = [k for k in RECORD_KEYS if k not in record]
    if missing:
        raise ProbeError(f"The record has no keys {missing}. Nothing was sent. Pass a record of a Deliver run.", 2)
    return record


def choose_clips(success: np.ndarray, count: int, seed: int) -> list[int]:
    """Return sorted scene numbers: half with success and half without when both exist."""
    total = len(success)
    if not 1 <= count <= total:
        raise ProbeError(f"--clips must be 1 to {total}, got {count}. Nothing was sent. Pass a smaller --clips.", 2)
    rng = np.random.default_rng(seed)
    good = rng.permutation(np.flatnonzero(success))
    bad = rng.permutation(np.flatnonzero(~success.astype(bool)))
    take_good = min(len(good), max(count // 2, count - len(bad)))
    chosen = np.concatenate((good[:take_good], bad[: count - take_good]))
    return sorted(int(s) for s in chosen)


def frame_index(record: dict, scene: int, frames: int, mode: str, every: int) -> list[int]:
    length = torch.tensor([int(record["length"][scene])], dtype=torch.long)
    return [int(i) for i in clip_index(length, frames, every, mode)[0]]


def draw_pngs(record: dict, spec: SceneSpec, scene: int, index: list[int], pixels: int) -> list[bytes]:
    cam = Camera(pixels, spec.arena_half + 0.25)  # the view of tests/test_camera.py
    rows = torch.tensor([scene], dtype=torch.long)
    frames = gather_frames(record, ("robot", "crates", "held"), ("bays", "pillars"), rows, torch.tensor([index]), "cpu")
    clip = render_clip(DELIVER.draw, frames, spec, cam)[0].numpy()
    out = []
    for picture in clip:
        buf = io.BytesIO()
        Image.fromarray(picture).save(buf, format="PNG")  # PIL writes no text chunk by default
        out.append(buf.getvalue())
    return out


# ---- questions and true answers --------------------------------------------------------------


def questions(num_crates: int, num_frames: int, has_wall: bool, floor_m: float) -> dict[str, dict]:
    def noul(text: str, yes: str, no: str) -> dict:
        return {"type": "noul", "instructions": f"{LEGEND} {text}", "criteria": {"true": yes, "false": no}}

    out = {"holding": noul("In the last frame, does the robot hold a crate?",
                           "A crate has a dark rim and sits at the robot.", "No crate has a dark rim.")}
    if has_wall:
        out["room"] = {"type": "choice", "instructions": f"{LEGEND} In the last frame, which room holds the robot?",
                       "criteria": {"left": "The robot is left of the grey wall bar.", "right": "The robot is right of the grey wall bar."}}
    out["in_bays"] = {"type": "choice", "instructions": f"{LEGEND} In the last frame, how many crates have their centre inside the ring of their colour?",
                      "criteria": {str(k): f"{k} crates are inside their ring." for k in range(num_crates + 1)}}
    out["all_delivered"] = noul("Did the scene end with each crate inside the ring of its colour?",
                                "In the last frame, each crate is inside its ring.", "In the last frame, at least one crate is outside its ring.")
    if num_frames > 1:
        out["moved"] = noul(f"Did the robot move more than {MOVE_M} m between the first and the last frame? The floor is {floor_m:g} m wide.",
                            "The dark disc is at a clearly different place.", "The dark disc is at almost the same place.")
    return out


def truths(record: dict, scene: int, index: list[int]) -> dict[str, str]:
    first, last = index[0], index[-1]
    crates = np.asarray(record["crates"][scene, last], dtype=np.float64)
    in_bay = np.linalg.norm(crates - np.asarray(record["bays"][scene], dtype=np.float64), axis=-1) < float(record["bay_tol"])
    robot = np.asarray(record["robot"][scene], dtype=np.float64)
    out = {"holding": "yes" if int(record["held"][scene, last]) >= 0 else "no"}
    walls = np.asarray(record["walls"], dtype=np.float64).reshape(-1, 4)
    if len(walls):
        wall_x = float(((walls[:, 0] + walls[:, 2]) / 2).mean())
        out["room"] = "left" if robot[last, 0] < wall_x else "right"
    out["in_bays"] = str(int(in_bay.sum()))
    out["all_delivered"] = "yes" if bool(in_bay.all()) else "no"
    if len(index) > 1:
        out["moved"] = "yes" if float(np.linalg.norm(robot[last, :2] - robot[first, :2])) > MOVE_M else "no"
    return out


# ---- request ---------------------------------------------------------------------------------


def encode_assets(pngs: list[bytes]) -> tuple[list[str], dict[str, dict]]:
    """Return the refs and the assets map (open part O2: a UUID as the ref)."""
    refs = [str(uuid.UUID(bytes=hashlib.sha256(f"{k}:".encode() + png).digest()[:16])) for k, png in enumerate(pngs)]
    assets = {ref: {"type": "image", "format": "png", "data_base64": base64.b64encode(png).decode("ascii")} for ref, png in zip(refs, pngs)}
    return refs, assets


def build_request(model: str, pngs: list[bytes], seconds_ago: list[float], qs: dict[str, dict]) -> dict:
    """Return the JSON body. Open part O1: the shape of `state` is our choice."""
    refs, assets = encode_assets(pngs)
    state = {"description": "Top-down camera frames of one robot, oldest first. The last frame is now.",
             "frames": [{"seconds_ago": s, "frame": ref} for s, ref in zip(seconds_ago, refs)]}
    return {"model": model, "state": state, "questions": qs, "assets": assets}


def without_images(body: dict) -> dict:
    assets = {ref: {**a, "data_base64": "sha256:" + hashlib.sha256(base64.b64decode(a["data_base64"])).hexdigest()}
              for ref, a in body["assets"].items()}
    return {**body, "assets": assets}


def headers(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}", "TypeSafe-Danger-Zone-Images": "true",
            "Content-Type": "application/json", "User-Agent": USER_AGENT}


# ---- sending ---------------------------------------------------------------------------------


def send_once(url: str, data: bytes, head: dict[str, str], timeout: float) -> tuple[int, bytes]:
    """Return (status, body). Raise TimeoutError on a timeout, ProbeError when there is no connection."""
    req = urllib.request.Request(url, data=data, headers=head, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()
    except urllib.error.URLError as err:
        if isinstance(err.reason, (TimeoutError, socket.timeout)):
            raise TimeoutError(str(err.reason)) from err
        raise ProbeError(f"No connection to {url}: {err.reason}. The run stopped; done clips are saved. Check the network, then run the same command again.") from err


class Budget:
    def __init__(self, max_calls: int, max_usd: float, spent_usd: float, largest_usd: float) -> None:
        self.max_calls, self.max_usd, self.spent_usd, self.largest_usd = max_calls, max_usd, spent_usd, largest_usd
        self.calls = 0

    def take_call(self) -> None:
        if self.calls >= self.max_calls:
            raise BudgetStop(f"The run reached --max-calls {self.max_calls}. It sent no more requests. Raise --max-calls to go on.")
        if self.spent_usd + self.largest_usd > self.max_usd:
            raise BudgetStop(f"The spend ${self.spent_usd:.4f} plus one call (${self.largest_usd:.4f}) would pass --max-usd {self.max_usd}. "
                             "It sent no more requests. Raise --max-usd to go on.")
        self.calls += 1

    def add(self, usd: float) -> None:
        self.spent_usd += usd
        self.largest_usd = max(self.largest_usd, usd)


def send_with_retry(url: str, body: dict, key: str, timeout: float, retry_wait: float, budget: Budget) -> tuple[int, bytes, float, int]:
    """Return (status, body, latency in s, attempts) of the first answer that is not a retry status."""
    data = json.dumps(body).encode("utf-8")
    head = headers(key)
    for attempt in range(MAX_RETRIES + 1):
        budget.take_call()
        start = time.perf_counter()
        try:
            status, raw = send_once(url, data, head, timeout)
            reason = f"status {status}"
        except TimeoutError:
            status, raw, reason = None, b"", f"a timeout after {timeout} s"
        latency = time.perf_counter() - start
        if status is not None and status not in RETRY_STATUS:
            if status >= 400:
                text = raw[:500].decode("utf-8", errors="replace")
                check = CHECKS.get(status, "Check the status page of the vendor, then run the same command again.")
                raise ProbeError(f"The API answered {status}: {text}. The run stopped; done clips are saved. {check}")
            return status, raw, latency, attempt + 1
        if attempt < MAX_RETRIES:
            time.sleep(retry_wait * 2**attempt)
    raise ProbeError(f"The API gave {reason} {MAX_RETRIES + 1} times. The run stopped; done clips are saved. Wait some minutes, then run the same command again.")


def call_cost(response: object) -> tuple[int, float]:
    """Return (input tokens, USD) from a response. Open part O3: no token count is known before the call."""
    usage = response.get("usage") if isinstance(response, dict) else None
    tokens = usage.get("input_tokens") if isinstance(usage, dict) else None
    tokens = int(tokens) if isinstance(tokens, (int, float)) else 0
    return tokens, tokens * USD_PER_INPUT_TOKEN


# ---- files -----------------------------------------------------------------------------------


def write_text(path: Path, text: str, secret: str) -> None:
    if secret and secret in text:
        raise RuntimeError(f"The text for {path.name} holds the API key. Nothing was written. This is a bug in jev_probe.py.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def clip_files(out: Path) -> list[Path]:
    return sorted(out.glob("*/clip*.json"))  # dry-run files are one folder deeper


def spent_usd(out: Path) -> tuple[float, float]:
    """Return the spend of all saved clips and the cost of the largest one."""
    costs = [call_cost(json.loads(p.read_text(encoding="utf-8")).get("response"))[1] for p in clip_files(out)]
    return sum(costs), max(costs, default=0.0)


# ---- scores ----------------------------------------------------------------------------------


def score_answer(kind: str, answer: object, truth: str) -> dict | None:
    """Return pick, confidence of the pick, probability of the truth, and correct; None for a bad answer."""
    if not isinstance(answer, dict):
        return None
    if kind == "noul":
        p = answer.get("noul")
        if not isinstance(p, (int, float)) or not 0.0 <= p <= 1.0:
            return None
        pick = "yes" if p >= 0.5 else "no"
        conf, p_true = max(p, 1.0 - p), (p if truth == "yes" else 1.0 - p)
    else:
        probs, pick = answer.get("probabilities"), answer.get("choice")
        if not isinstance(probs, dict) or pick not in probs:
            return None
        conf, p_true = float(probs[pick]), float(probs.get(truth, 0.0))
    return {"pick": pick, "conf": float(conf), "p_true": float(p_true), "correct": pick == truth}


def ece(conf: list[float], correct: list[bool], bins: int = 10) -> float:
    conf_a, ok = np.asarray(conf, dtype=np.float64), np.asarray(correct, dtype=np.float64)
    which = np.minimum((conf_a * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = which == b
        if m.any():
            total += m.sum() / len(conf_a) * abs(ok[m].mean() - conf_a[m].mean())
    return float(total)


def report(out: Path) -> dict:
    by_q: dict[tuple[str, str], dict] = {}
    tokens, latency, models, settings = [], [], set(), {}
    for path in clip_files(out):
        saved = json.loads(path.read_text(encoding="utf-8"))
        setting, resp = saved["setting_name"], saved.get("response")
        settings[setting] = settings.get(setting, 0) + 1
        tokens.append(call_cost(resp)[0])
        latency.append(saved["latency_s"])
        answers = resp.get("answers") if isinstance(resp, dict) else None
        if isinstance(resp, dict) and isinstance(resp.get("model"), str):
            models.add(resp["model"])
        for q, truth in saved["truth"].items():
            row = by_q.setdefault((setting, q), {"conf": [], "correct": [], "p_true": [], "truth": [], "bad": 0})
            kind = saved["request"]["questions"][q]["type"]
            s = score_answer(kind, answers.get(q) if isinstance(answers, dict) else None, truth)
            if s is None:
                row["bad"] += 1
                continue
            for k in ("conf", "correct", "p_true"):
                row[k].append(s[k])
            row["truth"].append(truth)
    rows = []
    for (setting, q), r in sorted(by_q.items()):
        n = len(r["correct"])
        common = max((r["truth"].count(t) for t in set(r["truth"])), default=0)
        rows.append({"setting": setting, "question": q, "n": n, "bad_answers": r["bad"],
                     "accuracy": float(np.mean(r["correct"])) if n else None,
                     "majority": common / n if n else None,
                     "ece": ece(r["conf"], r["correct"]) if n else None,
                     "mean_p_true": float(np.mean(r["p_true"])) if n else None})
    lat = np.asarray(latency, dtype=np.float64)
    return {"clips": settings, "scores": rows, "input_tokens": tokens, "total_input_tokens": int(sum(tokens)),
            "cost_usd": sum(tokens) * USD_PER_INPUT_TOKEN,
            "latency_s": {"median": float(np.median(lat)), "p95": float(np.percentile(lat, 95))} if len(lat) else None,
            "models": sorted(models)}


def print_report(rep: dict) -> None:
    def f(v: float | None) -> str:
        return "-" if v is None else f"{v:.3f}"

    print(f"{'setting':<22}{'question':<15}{'n':>5}{'acc':>8}{'major':>8}{'ece':>8}{'p_true':>8}{'bad':>5}")
    for r in rep["scores"]:
        print(f"{r['setting']:<22}{r['question']:<15}{r['n']:>5}{f(r['accuracy']):>8}{f(r['majority']):>8}{f(r['ece']):>8}{f(r['mean_p_true']):>8}{r['bad_answers']:>5}")
    tok = rep["input_tokens"]
    if tok:
        print(f"calls {len(tok)}, input tokens per call mean {np.mean(tok):.0f} max {max(tok)}, total {rep['total_input_tokens']}, cost ${rep['cost_usd']:.4f}")
    if rep["latency_s"]:
        print(f"latency median {rep['latency_s']['median']:.2f} s, p95 {rep['latency_s']['p95']:.2f} s; models {rep['models']}")


# ---- run -------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--clips", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frames", type=int, choices=(1, 4, 8), default=1)
    p.add_argument("--mode", choices=("end", "spread"), default="end")
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--pixels", type=int, default=MIN_PIXELS)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--url", default=URL)
    p.add_argument("--send", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--max-calls", type=int, default=250)
    p.add_argument("--max-usd", type=float, default=2.0)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--retry-wait", type=float, default=2.0)
    return p.parse_args(argv)


def prepare(record: dict, spec: SceneSpec, scene: int, a: argparse.Namespace) -> tuple[dict, list[bytes], dict]:
    """Return (body, pngs, facts) for one clip."""
    index = frame_index(record, scene, a.frames, a.mode, a.every)
    pngs = draw_pngs(record, spec, scene, index, a.pixels)
    dt = float(record["dt"])
    seconds = [round((index[-1] - i) * dt, 3) for i in index]
    qs = questions(int(record["crates"].shape[2]), a.frames, len(spec.walls) > 0, 2 * spec.arena_half)
    body = build_request(a.model, pngs, seconds, qs)
    facts = {"scene": scene, "success": bool(record["success"][scene]), "index": index, "truth": truths(record, scene, index)}
    return body, pngs, facts


def run(a: argparse.Namespace, key: str) -> int:
    out = Path(a.out)
    if a.report_only:
        rep = report(out)
        write_text(out / "report.json", json.dumps(rep, indent=1), key)
        print_report(rep)
        return 0
    if not MIN_PIXELS <= a.pixels <= MAX_PIXELS:
        raise ProbeError(f"--pixels must be {MIN_PIXELS} to {MAX_PIXELS}, got {a.pixels}. The API refuses other sizes; nothing was drawn or sent. Pass --pixels 280.", 2)
    if a.every < 1:
        raise ProbeError(f"--every must be 1 or more, got {a.every}. Nothing was sent. Pass a positive step count.", 2)
    record = load_record(a.record)
    spec = SceneSpec.from_record(record)
    scenes = choose_clips(np.asarray(record["success"], dtype=bool), a.clips, a.seed)
    name = f"f{a.frames}_{a.mode}_e{a.every}_p{a.pixels}"
    setting = {"frames": a.frames, "mode": a.mode, "every": a.every, "pixels": a.pixels, "model": a.model}
    todo = [s for s in scenes if not (out / name / f"clip{s:05d}.json").exists()]
    if a.dry_run:
        for scene in scenes[:DRY_RUN_CLIPS]:
            body, pngs, facts = prepare(record, spec, scene, a)
            base = out / "dry_run" / name / f"clip{scene:05d}"
            write_text(base.with_name(base.name + ".request.json"), json.dumps({**facts, "request": without_images(body)}, indent=1), key)
            for k, png in enumerate(pngs):
                (base.with_name(f"{base.name}_f{k}.png")).write_bytes(png)
        print(f"Dry run: wrote {min(DRY_RUN_CLIPS, len(scenes))} requests and their pictures to {out / 'dry_run' / name}. Nothing was sent.")
        return 0
    if not a.send or not key:
        need = [x for x, ok in (("the flag --send", a.send), (f"the variable {KEY_VAR}", bool(key))) if not ok]
        print(f"Would send {len(todo)} of {len(scenes)} clips of {name} to {a.url}. Nothing was sent. Add {' and '.join(need)} to send.")
        return 2
    budget = Budget(a.max_calls, a.max_usd, *spent_usd(out))
    for scene in todo:
        body, _, facts = prepare(record, spec, scene, a)
        status, raw, latency, attempts = send_with_retry(a.url, body, key, a.timeout, a.retry_wait, budget)
        try:
            response: object = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            response = {"unparsed": raw[:2000].decode("utf-8", errors="replace")}
            print(f"clip {scene}: the answer is not JSON. The file keeps the first 2000 characters; the report counts it as a bad answer.")
        budget.add(call_cost(response)[1])
        saved = {"setting_name": name, "setting": setting, **facts, "request": without_images(body), "response": response,
                 "status": status, "latency_s": latency, "attempts": attempts, "sent_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        write_text(out / name / f"clip{scene:05d}.json", json.dumps(saved, indent=1), key)
        print(f"clip {scene}: status {status}, {latency:.2f} s, spend ${budget.spent_usd:.4f}")
    rep = report(out)
    write_text(out / "report.json", json.dumps(rep, indent=1), key)
    print_report(rep)
    return 0


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    key = os.environ.get(KEY_VAR, "").strip()
    try:
        return run(a, key)
    except ProbeError as err:
        print(f"jev_probe stopped: {err}", file=sys.stderr)
        return err.code
    except BudgetStop as err:
        print(f"jev_probe stopped: {err}", file=sys.stderr)
        rep = report(Path(a.out))
        write_text(Path(a.out) / "report.json", json.dumps(rep, indent=1), key)
        print_report(rep)
        return 3


if __name__ == "__main__":
    sys.exit(main())
