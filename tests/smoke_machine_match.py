#!/usr/bin/env python
"""scripts/24_machine_match.py without a GPU.

  python tests/smoke_machine_match.py           # a second or two; prints PASS at the end

Builds a small made-up recorded session (pictures, stored activations, the log), then runs the real script three
times with a stand-in for the model:
  - a machine that reproduces the stored activations almost exactly: inside the limits, same moves
  - a machine whose activations are 30% off: outside the limits
  - frames that differ little from each other, and a machine difference half that size: the cosine stays above
    0.999 and only the ratio catches it
  - a machine that turns the picture into a different number of tokens: outside the limits
It checks the two files the script writes and the numbers in them. The real model is not involved, so this says
nothing about how close two real GPUs are; only that the script measures and reports correctly.
The runs it creates in results/ are deleted at the end.
"""
import csv
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import common  # noqa: E402

spec = importlib.util.spec_from_file_location("machine_match", ROOT / "scripts" / "24_machine_match.py")
mm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mm)

LAYERS, DIM, FRAMES = 6, 48, 9
MOVES = ["climb", "hold", "descend", "turn_left", "forward", "tilt_down", "hold", "climb", "back"]


def build_session(folder: Path) -> dict:
    """A session folder as the flight server leaves it; returns the stored activations by prompt text."""
    rng = np.random.default_rng(1)
    (folder / "frames").mkdir(parents=True)
    (folder / "activations").mkdir()
    cfg = common.load_yaml(common.CONFIGS / "flight_low_schedule.yaml")
    (folder / "session.json").write_text(json.dumps({"session": "made_up01", "policy": "qwen2.5-vl-7b",
                                                     "config": cfg, "git_hash": "0" * 40}))
    stored, rows = {}, []
    for i in range(1, FRAMES + 1):
        name = f"{i:06d}"
        buf = io.BytesIO()
        Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(buf, "JPEG")
        (folder / "frames" / f"{name}.jpg").write_bytes(buf.getvalue())
        instruction = f"You are flying a small camera drone. Frame {i}."
        acts = {"img_mean": rng.normal(0, 3, (LAYERS, DIM)).astype(np.float16),
                "last": rng.normal(0, 5, (LAYERS, DIM)).astype(np.float16),
                "vision_tower": rng.normal(0, 1, DIM).astype(np.float16),
                "n_image_tokens": np.int32(256)}
        np.savez(folder / "activations" / f"{name}.npz", instruction=instruction, **acts)
        stored[instruction] = (acts, MOVES[i - 1])
        rows.append({"frame_file": f"frames/{name}.jpg", "raw_text": MOVES[i - 1]})
    with (folder / "commands.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame_file", "raw_text"])
        w.writeheader()
        w.writerows(rows)
    return stored


class OtherMachine:
    """Returns the stored activations with a relative error, as a second machine would."""

    def __init__(self, stored: dict, error: float, tokens: int = 256):
        self.stored, self.error, self.tokens = stored, error, tokens
        self.rng = np.random.default_rng(2)
        self.last_acts = None

    def act(self, image, instruction, telemetry=None):
        assert image.mode == "RGB" and image.size == (64, 48), (image.mode, image.size)
        acts, move = self.stored[instruction]
        out = {}
        for k in ("img_mean", "last", "vision_tower"):
            x = acts[k].astype(np.float32)
            out[k] = (x + self.error * np.abs(x).mean() * self.rng.normal(0, 1, x.shape)).astype(np.float16)
        out["n_image_tokens"] = np.int32(self.tokens)
        self.last_acts = out
        return (move if self.error < 0.1 else "hold"), None


def run(folder: Path, policy, *extra) -> tuple[dict, list, Path]:
    mm.load_policy = lambda key, cfg: policy
    time.sleep(1.1)                                  # run folders are named to the second
    before = set(common.RESULTS.glob("*-machine_match"))
    sys.argv = ["24_machine_match.py", "--ref", str(folder), "--model", "qwen2.5-vl-7b", *extra]
    mm.main()
    (out,) = set(common.RESULTS.glob("*-machine_match")) - before
    with (out / "machine_match.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    return json.loads((out / "machine_match.json").read_text()), rows, out


def main():
    tmp = Path(tempfile.mkdtemp(prefix="dlp_match_"))
    stored = build_session(tmp / "made_up01")
    runs = []

    # ---------------------------------------------------------------- a machine that reproduces the session
    report, rows, out = run(tmp / "made_up01", OtherMachine(stored, 1e-4))
    runs.append(out)
    assert report["within_limits"] is True and report["limits"] == {"max_ratio": 0.05}, report
    assert report["frames_replayed"] == FRAMES and len(rows) == FRAMES * 3, (report["frames_replayed"], len(rows))
    assert set(report["readouts"]) == {"img_mean", "last", "vision_tower"}
    assert report["readouts"]["img_mean"]["layers"] == LAYERS and report["readouts"]["vision_tower"]["layers"] == 1
    for name, s in report["readouts"].items():
        assert s["cosine_min"] > 0.9999 and s["ratio_max"] < 0.01 and s["rel_error_max"] < 0.01, (name, s)
    assert report["same_move"] == {"frames": FRAMES, "same": FRAMES, "share": 1.0}, report["same_move"]
    assert report["all_same_n_image_tokens"] is True
    assert {"host", "packages", "gpu", "model"} <= set(report["this_machine"]), report["this_machine"]
    assert "not recorded" in report["reference_machine"]
    for f in ("config.yaml", "git_hash.txt", "env.lock", "command.txt"):
        assert (out / f).exists(), f

    # ---------------------------------------------------------------- one that is 30% off
    report, rows, out = run(tmp / "made_up01", OtherMachine(stored, 0.3))
    runs.append(out)
    assert report["within_limits"] is False
    s = report["readouts"]["img_mean"]
    # noise of 0.3 x mean|x| against a spread of about 1.25 x mean|x| for a normal: a ratio near 0.24
    assert 0.15 < s["ratio_max"] < 0.4 and s["cosine_min"] < 0.99, s
    assert report["same_move"]["same"] == MOVES.count("hold"), report["same_move"]

    # ---------------------------------------------------------------- one whose pictures tokenise differently
    report, rows, out = run(tmp / "made_up01", OtherMachine(stored, 1e-4, tokens=196))
    runs.append(out)
    assert report["within_limits"] is False and report["all_same_n_image_tokens"] is False
    assert all(r["same_n_image_tokens"] == "False" for r in rows)

    # ---------------------------------------------------------------- a small shared offset: cosine hides it
    # Frames that differ little from each other (as last-token activations do): a difference between machines
    # of half the spread leaves the cosine above 0.999, and only the ratio shows it.
    close = {k: ({**acts, "last": (np.float16(40.0) + acts["last"] / np.float16(20.0))}, move)
             for k, (acts, move) in stored.items()}
    folder = tmp / "made_up02"
    shutil.copytree(tmp / "made_up01", folder)
    for npz in sorted((folder / "activations").glob("*.npz")):
        z = dict(np.load(npz))
        np.savez(npz, **{**z, "last": close[str(z["instruction"])][0]["last"]})

    class Offset(OtherMachine):
        def act(self, image, instruction, telemetry=None):
            move, _ = super().act(image, instruction, telemetry)
            self.last_acts["last"] = (self.last_acts["last"].astype(np.float32)
                                      + 0.125 * self.rng.normal(0, 1, (LAYERS, DIM))).astype(np.float16)
            return move, None
    report, rows, out = run(folder, Offset(close, 1e-5))
    runs.append(out)
    s = report["readouts"]["last"]
    assert s["cosine_min"] > 0.999 and s["ratio_max"] > 0.3 and report["within_limits"] is False, s

    # ---------------------------------------------------------------- --limit takes an evenly spaced subset
    report, rows, out = run(tmp / "made_up01", OtherMachine(stored, 1e-4), "--limit", "4")
    runs.append(out)
    assert report["frames_replayed"] == 4 and sorted({r["frame"] for r in rows}) == ["000001", "000004", "000006", "000009"], rows

    # ---------------------------------------------------------------- a folder that is not a recorded session
    try:
        run(tmp, OtherMachine(stored, 1e-4))
    except SystemExit as e:
        assert "session.json" in str(e), e
    else:
        sys.exit("FAIL: a folder without session.json should have been refused")

    for r in runs:
        shutil.rmtree(r, ignore_errors=True)
    shutil.rmtree(tmp)
    print("PASS")


if __name__ == "__main__":
    main()
