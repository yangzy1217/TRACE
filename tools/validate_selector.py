#!/usr/bin/env python3
"""Validate TRACE automatic regime selection without writing prediction masks."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

_HERE = Path(__file__).resolve().parent
_TRACE_ROOT = _HERE.parent
if str(_TRACE_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRACE_ROOT))

from trace_ovcd import algorithm as trace  # noqa: E402


def _split_prompts(s: str | None) -> list[str]:
    return trace.dense_response._split_prompts(s)


def _load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _case_from_config(path: Path, cli_args) -> dict:
    cfg = _load_config(path)
    return {
        "name": cfg.get("name") or cfg.get("_name") or path.stem,
        "img_a": cfg.get("img_a"),
        "img_b": cfg.get("img_b"),
        "prompt": cfg.get("prompt"),
        "conf": float(cfg.get("conf", cli_args.conf)),
        "settings": cfg,
    }


def _case_from_cli(args) -> dict:
    if not args.img_a or not args.img_b or not args.prompt:
        raise ValueError("Direct mode requires -a, -b, and --prompt.")
    return {
        "name": args.name or "case",
        "img_a": args.img_a,
        "img_b": args.img_b,
        "prompt": args.prompt,
        "conf": float(args.conf),
        "settings": {},
    }


def _make_selector_args(case: dict, cli_args) -> SimpleNamespace:
    return SimpleNamespace(
        auto_sample=int(cli_args.auto_sample),
        proto_anchor_json=str(cli_args.proto_anchor_json),
        tau_area=float(cli_args.tau_area),
        tau_count=float(cli_args.tau_count),
        instanceability_thresh=float(cli_args.instanceability_thresh),
        no_sparse=False,
        fuse_mode="union",
    )


def _auto_conf_probe(processor, pairs, prompts: list[str], cli_args) -> dict:
    """Call the exact single-pass confidence APS used by formal TRACE."""
    return trace.estimate_conf_operating_points(
        processor, pairs, prompts, cli_args, state_cache=None)


def _build_model(args):
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(int(args.gpu))
    torch = trace.torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = trace.build_sam3_image_model(
        bpe_path=None,
        device=device,
        eval_mode=True,
        checkpoint_path=args.sam_ckpt,
        load_from_HF=False,
        enable_segmentation=True,
        enable_inst_interactivity=False,
        compile=False,
    )
    return model, device


def _selected_mode(selector_args: SimpleNamespace) -> str:
    if bool(selector_args.no_sparse):
        return "dense"
    return str(selector_args.fuse_mode)


def _evaluate_case(processor, case: dict, cli_args) -> dict:
    pa = Path(str(case["img_a"])).expanduser().resolve()
    pb = Path(str(case["img_b"])).expanduser().resolve()
    if not pa.exists() or not pb.exists():
        raise FileNotFoundError(f"Input path missing: {pa} or {pb}")
    if not pa.is_dir() or not pb.is_dir():
        raise ValueError("This validator expects directory inputs for stable dataset-level selection.")

    prompts = _split_prompts(str(case["prompt"]))
    if not prompts:
        raise ValueError(f"Empty prompt in case {case['name']}")
    pairs = trace.sparse_track._list_paired_image_paths(pa, pb)
    if not pairs:
        raise ValueError(f"No paired images found for case {case['name']}")

    sargs = _make_selector_args(case, cli_args)
    auto_conf = None
    selected_conf = float(case["conf"])
    ts, sim_thing, sim_stuff, margin = trace.classify_thing_stuff_text_proto(
        processor, prompts[0], sargs)

    stats = None
    scores = None
    probe_mode = ""
    probe_scores = None
    reason = "stuff"
    conf_reason = "config"
    if ts == "stuff":
        if cli_args.auto_conf:
            selected_conf = trace.DEFAULT_CONF_LOW
            conf_reason = "stuff-recall"
        processor.set_confidence_threshold(selected_conf)
        sargs.no_sparse = False
        sargs.fuse_mode = "union"
    else:
        if cli_args.auto_conf:
            auto_conf = _auto_conf_probe(processor, pairs, prompts, cli_args)
            selected_conf, conf_reason, probe_mode, probe_scores = (
                trace.select_dataset_conf(auto_conf, sargs))
            stats = (auto_conf["stats_low"] if selected_conf == trace.DEFAULT_CONF_LOW
                     else auto_conf["stats_high"])
        else:
            processor.set_confidence_threshold(selected_conf)
            stats = trace.estimate_instanceability(processor, pairs, prompts, sargs)

        mode, reason, scores = trace.select_thing_mode_from_instanceability(stats, sargs)

        processor.set_confidence_threshold(selected_conf)
        if mode == "dense":
            sargs.no_sparse = True
        else:
            sargs.no_sparse = False
            sargs.fuse_mode = "sparse"

    mode = _selected_mode(sargs)
    row = {
        "name": str(case["name"]),
        "prompt": prompts[0],
        "config_conf": float(case["conf"]),
        "selected_conf": selected_conf,
        "conf_match": ("yes" if abs(selected_conf - float(case["conf"])) < 1e-9 else "NO"),
        "conf_reason": conf_reason,
        "score_median": "" if auto_conf is None else auto_conf["score_median"],
        "n_low": "" if auto_conf is None else auto_conf["n_low"],
        "n_high": "" if auto_conf is None else auto_conf["n_high"],
        "high_retention": "" if auto_conf is None else auto_conf["high_retention"],
        "probe_mode": probe_mode,
        "probe_instanceability": "" if probe_scores is None else probe_scores["instanceability"],
        "probe_size_score": "" if probe_scores is None else probe_scores["size_score"],
        "probe_sparsity_score": "" if probe_scores is None else probe_scores["sparsity_score"],
        "ts": ts,
        "mode": mode,
        "reason": reason,
        "sim_thing": sim_thing,
        "sim_stuff": sim_stuff,
        "margin": margin,
        "sample_pairs": min(int(cli_args.auto_sample), len(pairs)),
        "pairs_total": len(pairs),
        "count_per_img": "",
        "relarea_med": "",
        "instanceability": "",
        "size_score": "",
        "sparsity_score": "",
    }
    if stats is not None:
        row.update({
            "count_per_img": stats["count_per_img"],
            "relarea_med": stats["relarea_med"],
            "instanceability": scores["instanceability"],
            "size_score": scores["size_score"],
            "sparsity_score": scores["sparsity_score"],
        })
    return row


def _fmt_float(x, nd=4) -> str:
    if x == "":
        return "-"
    return f"{float(x):.{nd}f}"


def _print_rows(rows: list[dict]) -> None:
    headers = [
        "name", "prompt", "cfgC", "selC", "match", "confWhy", "medS", "nLow", "nHigh", "keepH",
        "pMode", "pInst", "pSize", "pSparse",
        "ts", "mode", "reason", "simT", "simS", "margin",
        "inst", "size", "sparsity", "cnt/img", "relarea", "sample",
    ]
    table = []
    for r in rows:
        table.append([
            r["name"],
            r["prompt"],
            _fmt_float(r["config_conf"], 2),
            _fmt_float(r["selected_conf"], 2),
            r["conf_match"],
            r["conf_reason"],
            _fmt_float(r["score_median"], 3),
            r["n_low"] if r["n_low"] != "" else "-",
            r["n_high"] if r["n_high"] != "" else "-",
            _fmt_float(r["high_retention"], 3),
            r["probe_mode"] if r["probe_mode"] else "-",
            _fmt_float(r["probe_instanceability"], 3),
            _fmt_float(r["probe_size_score"], 3),
            _fmt_float(r["probe_sparsity_score"], 3),
            r["ts"],
            r["mode"],
            r["reason"],
            _fmt_float(r["sim_thing"]),
            _fmt_float(r["sim_stuff"]),
            _fmt_float(r["margin"]),
            _fmt_float(r["instanceability"], 3),
            _fmt_float(r["size_score"], 3),
            _fmt_float(r["sparsity_score"], 3),
            _fmt_float(r["count_per_img"], 1),
            _fmt_float(r["relarea_med"], 5),
            f"{r['sample_pairs']}/{r['pairs_total']}",
        ])
    widths = [len(h) for h in headers]
    for row in table:
        widths = [max(w, len(str(v))) for w, v in zip(widths, row)]
    print(" | ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("-+-".join("-" * w for w in widths))
    for row in table:
        print(" | ".join(str(v).ljust(w) for v, w in zip(row, widths)))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Validate TRACE text-prototype + area/count regime selector.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", nargs="*", default=None, help="One or more OVCD JSON config files.")
    p.add_argument("--name", type=str, default=None, help="Name for direct -a/-b mode.")
    p.add_argument("--img-a", "-a", type=str, default=None)
    p.add_argument("--img-b", "-b", type=str, default=None)
    p.add_argument("--prompt", type=str, default=None)
    p.add_argument("--sam-ckpt", type=str, default="./checkpoints/sam3.pt")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--gpu", type=int, default=None)
    p.add_argument("--conf", type=float, default=0.35,
                   help="Direct-mode fallback; config files override this per dataset.")
    p.add_argument("--auto-conf", action="store_true",
                   help="Choose confidence from one low-threshold APS proposal pass; no TRACE track inference.")
    p.add_argument("--auto-sample", type=int, default=trace.DEFAULT_AUTO_SAMPLE)
    p.add_argument("--proto-anchor-json", type=str, default=trace.DEFAULT_PROTO_ANCHOR_JSON)
    p.add_argument("--tau-area", type=float, default=trace.DEFAULT_TAU_AREA)
    p.add_argument("--tau-count", type=float, default=trace.DEFAULT_TAU_COUNT)
    p.add_argument("--instanceability-thresh", type=float,
                   default=trace.DEFAULT_INSTANCEABILITY_THRESH)
    p.add_argument("--csv-out", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cases = []
    if args.config:
        cases.extend(_case_from_config(Path(c), args) for c in args.config)
    else:
        cases.append(_case_from_cli(args))

    model, device = _build_model(args)
    print(f"[selector] device={device} ckpt={args.sam_ckpt}")
    print(f"[selector] auto_sample={args.auto_sample} "
          f"instanceability>={args.instanceability_thresh}, "
          f"tau_area={args.tau_area}, tau_count={args.tau_count}")
    if args.auto_conf:
        print(f"[selector] auto_conf: compare {trace.DEFAULT_CONF_LOW} vs "
              f"{trace.DEFAULT_CONF_HIGH}; "
              "single-pass APS rule: dense size<t or sparse sparsity>=1-t selects low")
    rows = []
    for case in cases:
        initial_conf = trace.DEFAULT_CONF_LOW if args.auto_conf else float(case["conf"])
        processor = trace.Sam3Processor(
            model, device=device, confidence_threshold=initial_conf)
        rows.append(_evaluate_case(processor, case, args))
    _print_rows(rows)

    if args.csv_out:
        out = Path(args.csv_out).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[selector] csv saved: {out}")


if __name__ == "__main__":
    main()
