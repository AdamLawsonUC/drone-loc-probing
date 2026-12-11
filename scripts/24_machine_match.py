#!/usr/bin/env python
"""Does this machine reproduce the activations another machine recorded?

Replays frames of a recorded flight session through the model exactly as the flight server did (the same picture
bytes and the same prompt text, both read back from the session's own files) and compares the fresh activations
with the stored ones. Run it on a new machine (a rented GPU) against a session recorded on wolfgang, before
pooling activations from the two machines in one probe.

Usage:
  python scripts/24_machine_match.py --ref <session folder> --model qwen2.5-vl-7b
  python scripts/24_machine_match.py --ref /workspace/ref/flights/1206_oval_model01 --model qwen2.5-vl-7b --limit 16
On a rented machine use the environment cloud/setup.sh built:  /workspace/dlp-venv/bin/python scripts/24_...

<session folder> is flights/<session>/ or a copy of part of it: session.json, commands.csv, and frames/NNNNNN.jpg
with activations/NNNNNN.npz for the frames to replay.

Produces, in results/<run_id>/:
  machine_match.csv    one row per frame and readout (img_mean, last, vision_tower): cosine similarity to the
                       stored activation (lowest and median over the layers), relative error (highest over the
                       layers), whether the picture became the same number of tokens, and whether the model
                       chose the same move
  machine_match.json   this machine, the machine that recorded the session (if its session.json says), the
                       summary per readout, and whether the summary is inside the limits below

The numbers per readout, each for the worst layer:
  ratio          the one that decides. For every dimension of the activation: the difference between the
                 machines divided by that dimension's spread between frames. The probes are ridge on
                 standardised features, so this is the machine's effect in the units a probe works in. `ratio` is
                 the median dimension; 0.02 means the machine moves a typical dimension by 2% of how much it
                 varies from frame to frame. ratio_p95 is the 95th percentile of the dimensions.
  ratio_overall  the same with all dimensions pooled before dividing; a few very large dimensions dominate it.
  cosine         reported, not used to decide. Activations of different frames share most of their size (on
                 1206_oval_model01 the spread between frames is 13 to 38% of an image-token activation and only
                 3 to 21% of a last-token one), so a cosine of 0.999 can hide a difference as large as the spread.
  rel_error      size of the difference divided by the size of the activation.
The limit (--max-ratio, default 0.05) is a starting point, not a published standard: ratio at most 0.05 at every
layer of every readout, and every picture the same number of tokens. Two different GPU models never agree bit for
bit in bfloat16, so "identical" is not the test. A ratio above the limit does not rule the machine out: it means
that readout should not be pooled across the two machines until a probe trained on one has been read on the
other, or the older sessions have been replayed on the new machine so that everything comes from one.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

READOUTS = ("img_mean", "last", "vision_tower")


def load_policy(model_key: str, cfg: dict):
    """The flight server's own model wrapper, with activation capture on. Tests replace this function."""
    spec = importlib.util.spec_from_file_location("flight_server", Path(__file__).resolve().parent / "80_flight_server.py")
    fs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fs)
    return fs.QwenPolicy(model_key, cfg, None, None, capture=True)


def as_layers(x: np.ndarray) -> np.ndarray:
    """(layers, D) float32; a single vector becomes one layer."""
    x = np.asarray(x, dtype=np.float32)
    return x[None, :] if x.ndim == 1 else x


def compare(stored: np.ndarray, fresh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per layer: cosine similarity and relative error of fresh against stored."""
    a, b = as_layers(stored), as_layers(fresh)
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    cos = (a * b).sum(1) / np.maximum(na * nb, 1e-12)
    rel = np.linalg.norm(a - b, axis=1) / np.maximum(na, 1e-12)
    return cos, rel


def clean(text: str) -> str:
    """The move text as commands.csv stores it."""
    return str(text).replace("\n", " ").replace(",", ";").strip().lower()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True, help="a recorded session folder (or a copy of part of one)")
    ap.add_argument("--model", required=True, help="key from configs/models.yaml; must be the model that flew the session")
    ap.add_argument("--limit", type=int, default=0, help="replay at most this many frames, evenly spaced (0 = all)")
    ap.add_argument("--max-ratio", type=float, default=0.05,
                    help="largest machine difference, as a share of the spread between frames, that counts as a match")
    args = ap.parse_args()

    ref = args.ref
    for need in ("session.json", "frames", "activations"):
        if not (ref / need).exists():
            sys.exit(f"{ref} has no {need}: --ref must be a session recorded with --save-frames --save-activations")
    session = json.loads((ref / "session.json").read_text())
    cfg = session["config"]
    if session.get("policy") not in (None, args.model):
        sys.exit(f"the session was flown by {session.get('policy')!r}, not {args.model!r}")

    pairs = [(ref / "frames" / (z.stem + ".jpg"), z) for z in sorted((ref / "activations").glob("*.npz"))]
    pairs = [(j, z) for j, z in pairs if j.exists()]
    if len(pairs) < 2:
        sys.exit(f"{ref} has {len(pairs)} frame(s) with both a picture and an activation file; at least 2 are needed")
    if args.limit and len(pairs) > args.limit:
        keep = np.unique(np.linspace(0, len(pairs) - 1, args.limit).round().astype(int))
        pairs = [pairs[i] for i in keep]

    logged = {}
    if (ref / "commands.csv").exists():
        with (ref / "commands.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                if row.get("frame_file"):
                    logged[Path(row["frame_file"]).stem] = clean(row.get("raw_text", ""))

    run = common.new_run("machine_match", config={"ref": str(ref), "model": args.model, "limit": args.limit,
                                                  "max_ratio": args.max_ratio,
                                                  "session": session.get("session"), "frames": len(pairs)})
    t0 = time.time()
    policy = load_policy(args.model, cfg)
    common.log_compute(run, "load_model", time.time() - t0)

    rows, same_move, same_tokens = [], [], []
    stored_all = {k: [] for k in READOUTS}
    fresh_all = {k: [] for k in READOUTS}
    t0 = time.time()
    for jpg, npz in pairs:
        z = np.load(npz)
        instruction = str(z["instruction"])
        image = Image.open(io.BytesIO(jpg.read_bytes())).convert("RGB")      # as Server.handle() opens it
        raw, _ = policy.act(image, instruction, None)
        fresh = getattr(policy, "last_acts", None)
        if fresh is None:
            sys.exit(f"the model returned no activations for {jpg.name}; capture failed on this machine")
        tokens_ok = int(z["n_image_tokens"]) == int(fresh["n_image_tokens"])
        same_tokens.append(tokens_ok)
        move_ok = None
        if npz.stem in logged:
            move_ok = logged[npz.stem] == clean(raw)
            same_move.append(move_ok)
        for k in READOUTS:
            if z[k].size == 0 or np.asarray(fresh[k]).size == 0:
                continue
            if as_layers(z[k]).shape != as_layers(fresh[k]).shape:
                sys.exit(f"{npz.name} {k}: stored shape {z[k].shape}, this machine {np.asarray(fresh[k]).shape}. "
                         f"This is not the same model.")
            cos, rel = compare(z[k], fresh[k])
            stored_all[k].append(as_layers(z[k]))
            fresh_all[k].append(as_layers(fresh[k]))
            rows.append({"frame": npz.stem, "readout": k, "cosine_min": float(cos.min()),
                         "cosine_median": float(np.median(cos)), "worst_layer": int(cos.argmin()),
                         "rel_error_max": float(rel.max()), "same_n_image_tokens": tokens_ok,
                         "same_move": "" if move_ok is None else move_ok,
                         "move_logged": logged.get(npz.stem, ""), "move_here": clean(raw)})
    common.log_compute(run, f"replay_{len(pairs)}_frames", time.time() - t0)

    with (run / "machine_match.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = {}
    for k in READOUTS:
        if not stored_all[k]:
            continue
        a, b = np.stack(stored_all[k]), np.stack(fresh_all[k])               # (frames, layers, D)
        machine = np.sqrt(((a - b) ** 2).mean(0))                            # (layers, D) difference between machines
        spread = a.std(0)                                                    # (layers, D) spread between frames
        varies = spread > 0                                                  # a dimension that never changes has no ratio
        per_dim = np.where(varies, machine / np.where(varies, spread, 1.0), np.nan)
        ratio = np.nanmedian(per_dim, axis=1)                                # per layer: the median dimension
        ratio_p95 = np.nanpercentile(per_dim, 95, axis=1)
        overall = np.sqrt((machine ** 2).mean(1)) / np.maximum(np.sqrt((spread ** 2).mean(1)), 1e-12)
        mine = [r for r in rows if r["readout"] == k]
        summary[k] = {"frames": len(mine), "layers": int(a.shape[1]),
                      "ratio_max": float(ratio.max()), "ratio_worst_layer": int(ratio.argmax()),
                      "ratio_median_layer": float(np.median(ratio)),
                      "ratio_p95_max": float(ratio_p95.max()), "ratio_overall_max": float(overall.max()),
                      "cosine_min": min(r["cosine_min"] for r in mine),
                      "cosine_median": float(np.median([r["cosine_median"] for r in mine])),
                      "rel_error_max": max(r["rel_error_max"] for r in mine)}

    within = all(same_tokens) and all(s["ratio_max"] <= args.max_ratio for s in summary.values())
    report = {"session": session.get("session"), "frames_replayed": len(pairs), "model": args.model,
              "this_machine": common.machine_info(args.model),
              "reference_machine": session.get("machine") or "not recorded in session.json (recorded before 11 Dec 2026)",
              "reference_git_hash": session.get("git_hash"),
              "limits": {"max_ratio": args.max_ratio},
              "all_same_n_image_tokens": bool(all(same_tokens)),
              "same_move": {"frames": len(same_move), "same": int(sum(same_move)),
                            "share": (float(np.mean(same_move)) if same_move else None)},
              "readouts": summary, "within_limits": bool(within)}
    common.dump_json(run / "machine_match.json", report)

    print(f"session {session.get('session')}: {len(pairs)} frames replayed on {report['this_machine']['gpu'].get('name', 'cpu')}")
    for k, s in summary.items():
        print(f"  {k:13s} ratio {s['ratio_max']:.4f} (worst layer, {s['ratio_worst_layer']}; p95 of dimensions "
              f"{s['ratio_p95_max']:.4f}; overall {s['ratio_overall_max']:.4f})   cosine min {s['cosine_min']:.6f}")
    print(f"  picture tokens the same on every frame: {'yes' if all(same_tokens) else 'NO'}")
    if same_move:
        print(f"  same move chosen: {sum(same_move)} of {len(same_move)} frames")
    print(f"within the limit (ratio <= {args.max_ratio} everywhere, same picture tokens): {'YES' if within else 'NO'}")
    print(f"written {run}")


if __name__ == "__main__":
    main()
