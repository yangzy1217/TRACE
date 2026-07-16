#!/usr/bin/env python3
"""TRACE inference pipeline and automatic regime selection."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


_HERE = Path(__file__).resolve().parent

from . import dual_track  # noqa: E402

sparse_track, dense_response = dual_track.sparse_track, dual_track.dense_response
torch, np, cv2, Image, tqdm = dual_track.torch, dual_track.np, dual_track.cv2, dual_track.Image, dual_track.tqdm
build_sam3_image_model, Sam3Processor = dual_track.build_sam3_image_model, dual_track.Sam3Processor


# ===================== APS: text prototypes + instance geometry =====================
DEFAULT_PROTO_ANCHOR_JSON = str(_HERE / "configs" / "thing_stuff_anchors.json")
DEFAULT_AUTO_SAMPLE = 10
DEFAULT_TAU_AREA = 0.01
DEFAULT_TAU_COUNT = 10.0
DEFAULT_INSTANCEABILITY_THRESH = 0.1
DEFAULT_RELAREA_EPS = 1e-6
DEFAULT_CONF_LOW = 0.15
DEFAULT_CONF_HIGH = 0.35


def _uniform_sample_pairs(pairs, sample: int):
    """Select a deterministic, approximately uniform subset of sorted pairs.

    The paired-image list is already sorted by filename.  Spreading indices
    over the full list avoids a potentially scene-biased prefix while keeping
    APS fully reproducible and independent of a random seed.
    """
    total = len(pairs)
    count = min(max(int(sample), 0), total)
    if count == 0:
        return []
    if count == total:
        return list(pairs)
    if count == 1:
        return [pairs[total // 2]]
    indices = [(i * (total - 1)) // (count - 1) for i in range(count)]
    return [pairs[i] for i in indices]


def _pair_cache_key(pair: tuple[Path, Path]) -> tuple[str, str]:
    """Return a stable key for an input pair used by the APS state cache."""
    pa, pb = pair
    return (str(Path(pa).expanduser().resolve()),
            str(Path(pb).expanduser().resolve()))


def _state_tree_to_cpu(value):
    """Detach and copy a nested SAM3 image state to CPU for later reuse."""
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _state_tree_to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_state_tree_to_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_state_tree_to_cpu(v) for v in value)
    if isinstance(value, np.ndarray):
        return value.copy()
    return value


def _state_tree_to_device(value, device):
    """Move a nested CPU-cached SAM3 image state back to the inference device."""
    if torch.is_tensor(value):
        return value.to(device=device, non_blocking=True)
    if isinstance(value, dict):
        return {k: _state_tree_to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [_state_tree_to_device(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(_state_tree_to_device(v, device) for v in value)
    return value


def _atomic_write_json(path: Path, payload: dict) -> None:
    """Publish a small worker-coordination JSON without exposing partial writes."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _apply_aps_payload(args, payload: dict) -> str:
    """Apply a rank-0 APS decision to the local worker arguments."""
    if payload.get("error"):
        raise RuntimeError(f"APS rank-0 failed: {payload['error']}")
    args.no_sparse = bool(payload["no_sparse"])
    args.fuse_mode = str(payload["fuse_mode"])
    args.conf = float(payload.get("conf", args.conf))
    args._aps_sample_count = int(payload.get("sample_count", 0))
    return str(payload["tag"])


def _load_anchor_json_file(path_like: str | os.PathLike) -> tuple[tuple[str, ...], tuple[str, ...]]:
    path = Path(path_like).expanduser()
    if not path.is_absolute():
        path = (_HERE / path).resolve()
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    thing = tuple(str(x).strip() for x in data.get("thing", []) if str(x).strip())
    stuff = tuple(str(x).strip() for x in data.get("stuff", []) if str(x).strip())
    if not thing or not stuff:
        raise ValueError(f"Anchor JSON must contain non-empty 'thing' and 'stuff' lists: {path}")
    return thing, stuff


def _l2_normalize(vec):
    return vec / (np.linalg.norm(vec) + 1e-12)


def _valid_text_tokens(text_out: dict):
    tensor_name = "language_features"
    if tensor_name not in text_out:
        keys = ", ".join(sorted(text_out.keys()))
        raise KeyError(f"SAM3 forward_text output has no {tensor_name!r}; keys: {keys}")
    t = text_out[tensor_name].float()
    if t.dim() == 3:
        if t.shape[1] == 1:
            t = t[:, 0, :]
        elif t.shape[0] == 1:
            t = t[0, :, :]
        else:
            raise ValueError(f"Unsupported text tensor shape for one prompt: {tuple(t.shape)}")
    elif t.dim() == 2:
        pass
    elif t.dim() == 1:
        t = t[None, :]
    else:
        raise ValueError(f"Unsupported text tensor shape: {tuple(t.shape)}")

    mask = text_out.get("language_mask")
    if mask is not None:
        m = mask.reshape(-1).bool()
        if m.numel() == t.shape[0] and int(m.sum()) > 0:
            t = t[m]
    return t


@torch.inference_mode()
def _sam3_text_embedding(processor, prompt: str):
    text_out = processor.model.backbone.forward_text([prompt], device=processor.device)
    tokens = _valid_text_tokens(text_out)
    vec = tokens.mean(dim=0)
    return _l2_normalize(vec.detach().float().cpu().numpy())


def _resolve_anchor_json(path_like: str | os.PathLike) -> Path:
    path = Path(path_like).expanduser()
    if not path.is_absolute():
        path = (_HERE / path).resolve()
    return path


def _load_proto_anchor_terms(args) -> tuple[tuple[str, ...], tuple[str, ...], str]:
    path = _resolve_anchor_json(getattr(args, "proto_anchor_json", DEFAULT_PROTO_ANCHOR_JSON))
    cache = getattr(args, "_proto_anchor_cache", None)
    key = str(path)
    if cache is not None and cache.get("key") == key:
        return cache["thing"], cache["stuff"], key
    thing, stuff = _load_anchor_json_file(path)
    args._proto_anchor_cache = {"key": key, "thing": thing, "stuff": stuff}
    return thing, stuff, key


def _get_text_prototypes(processor, args):
    cache = getattr(args, "_text_proto_cache", None)
    thing_terms, stuff_terms, anchor_key = _load_proto_anchor_terms(args)
    key = anchor_key
    if cache is not None and cache.get("key") == key:
        return cache["thing"], cache["stuff"], cache["proto_sim"]

    thing_emb = np.stack([
        _sam3_text_embedding(processor, term)
        for term in thing_terms
    ], axis=0)
    stuff_emb = np.stack([
        _sam3_text_embedding(processor, term)
        for term in stuff_terms
    ], axis=0)
    thing_proto = _l2_normalize(thing_emb.mean(axis=0))
    stuff_proto = _l2_normalize(stuff_emb.mean(axis=0))
    proto_sim = float(thing_proto @ stuff_proto)
    args._text_proto_cache = {
        "key": key,
        "thing": thing_proto,
        "stuff": stuff_proto,
        "proto_sim": proto_sim,
    }
    return thing_proto, stuff_proto, proto_sim


def classify_thing_stuff_text_proto(processor, prompt: str, args) -> tuple[str, float, float, float]:
    thing_proto, stuff_proto, _ = _get_text_prototypes(processor, args)
    emb = _sam3_text_embedding(processor, prompt)
    sim_thing = float(emb @ thing_proto)
    sim_stuff = float(emb @ stuff_proto)
    margin = sim_thing - sim_stuff
    return ("thing" if sim_thing >= sim_stuff else "stuff",
            sim_thing, sim_stuff, margin)


@torch.inference_mode()
def estimate_instanceability(
    processor,
    pairs,
    prompts,
    args,
    state_cache: dict[tuple[str, str], tuple[dict, dict]] | None = None,
) -> dict[str, float]:
    """Estimate instanceability from mask area and count on a uniform sample."""
    inst_prompt = prompts[0] if prompts else ""
    sampled_pairs = _uniform_sample_pairs(pairs, int(args.auto_sample))
    areas: list[float] = []
    n_inst = 0
    n_img = 0

    for ipa, ipb in sampled_pairs:
        try:
            pil_a, pil_b, _, _ = dense_response._load_pair_pils(ipa, ipb)
        except Exception:
            continue

        state_a = processor.set_image(pil_a)
        state_b = processor.set_image(pil_b)
        if state_cache is not None:
            # Cache the pure image-backbone states before any text/geometry prompt
            # mutates them. CPU offload keeps APS from retaining N pairs on GPU.
            state_cache[_pair_cache_key((ipa, ipb))] = (
                _state_tree_to_cpu(state_a),
                _state_tree_to_cpu(state_b),
            )
        h = int(state_a["original_height"])
        w = int(state_a["original_width"])
        denom = float(h * w)
        if denom <= 0:
            continue

        _, inst_a, state_a = dual_track._instances_from_state(processor, state_a, inst_prompt)
        _, inst_b, state_b = dual_track._instances_from_state(processor, state_b, inst_prompt)

        for inst in (inst_a, inst_b):
            n_img += 1
            n_inst += len(inst)
            for m in inst:
                a = float(np.count_nonzero(m)) / denom
                if a > 0.0:
                    areas.append(a)

    relarea = float(np.median(areas)) if areas else 0.0
    count_per_img = (n_inst / n_img) if n_img > 0 else 0.0
    return {
        "relarea_med": float(relarea),
        "count_per_img": float(count_per_img),
        "n_inst": float(n_inst),
        "n_img": float(n_img),
    }


def _scores_numpy(scores) -> np.ndarray:
    if scores is None:
        return np.empty((0,), dtype=np.float32)
    if torch.is_tensor(scores):
        return scores.detach().float().cpu().numpy().reshape(-1)
    return np.asarray(scores, dtype=np.float32).reshape(-1)


def _geometry_stats(areas: list[float], n_inst: int, n_img: int) -> dict[str, float]:
    return {
        "relarea_med": float(np.median(areas)) if areas else 0.0,
        "count_per_img": float(n_inst / n_img) if n_img > 0 else 0.0,
        "n_inst": float(n_inst),
        "n_img": float(n_img),
    }


@torch.inference_mode()
def estimate_conf_operating_points(
    processor,
    pairs,
    prompts,
    args,
    state_cache: dict[tuple[str, str], tuple[dict, dict]] | None = None,
) -> dict[str, object]:
    """Estimate 0.15/0.35 proposal geometry from one low-confidence APS pass."""
    low, high = DEFAULT_CONF_LOW, DEFAULT_CONF_HIGH
    processor.set_confidence_threshold(low)
    inst_prompt = prompts[0] if prompts else ""
    sampled_pairs = _uniform_sample_pairs(pairs, int(args.auto_sample))
    all_scores: list[float] = []
    areas_low: list[float] = []
    areas_high: list[float] = []
    n_low = 0
    n_high = 0
    n_img = 0

    for ipa, ipb in sampled_pairs:
        try:
            pil_a, pil_b, _, _ = dense_response._load_pair_pils(ipa, ipb)
        except Exception:
            continue
        state_a = processor.set_image(pil_a)
        state_b = processor.set_image(pil_b)
        if state_cache is not None:
            state_cache[_pair_cache_key((ipa, ipb))] = (
                _state_tree_to_cpu(state_a),
                _state_tree_to_cpu(state_b),
            )

        for state in (state_a, state_b):
            _, instances, state = dual_track._instances_from_state(
                processor, state, inst_prompt)
            scores = _scores_numpy(state.get("scores"))
            usable = min(len(instances), int(scores.size))
            instances = instances[:usable]
            scores = scores[:usable]
            n_img += 1
            n_low += usable
            n_high += int((scores > high).sum())
            all_scores.extend(float(x) for x in scores)

            denom = float(int(state["original_height"]) * int(state["original_width"]))
            if denom <= 0:
                continue
            for mask, score in zip(instances, scores):
                area = float(np.count_nonzero(mask)) / denom
                if area <= 0.0:
                    continue
                areas_low.append(area)
                if float(score) > high:
                    areas_high.append(area)

    return {
        "score_median": float(np.median(all_scores)) if all_scores else float("nan"),
        "n_low": n_low,
        "n_high": n_high,
        "high_retention": float(n_high / n_low) if n_low > 0 else 0.0,
        "stats_low": _geometry_stats(areas_low, n_low, n_img),
        "stats_high": _geometry_stats(areas_high, n_high, n_img),
    }


def compute_instanceability_score(stats: dict[str, float], args) -> dict[str, float]:
    count_per_img = float(stats["count_per_img"])
    relarea = float(stats["relarea_med"])
    tau_area = float(args.tau_area)
    tau_count = float(args.tau_count)
    size_score = relarea / (relarea + tau_area + DEFAULT_RELAREA_EPS)
    sparsity_score = tau_count / (count_per_img + tau_count + DEFAULT_RELAREA_EPS)
    score = size_score * sparsity_score
    return {
        "instanceability": float(score),
        "size_score": float(size_score),
        "sparsity_score": float(sparsity_score),
    }


def select_thing_mode_from_instanceability(stats: dict[str, float], args) -> tuple[str, str, dict[str, float]]:
    scores = compute_instanceability_score(stats, args)
    if scores["instanceability"] >= float(args.instanceability_thresh):
        return "sparse", "instanceable", scores
    return "dense", "low-instanceability", scores


def select_dataset_conf(probe: dict[str, object], args) -> tuple[float, str, str, dict[str, float]]:
    """Choose one dataset confidence from recall-endpoint APS geometry."""
    low_stats = probe["stats_low"]
    low_mode, _, low_scores = select_thing_mode_from_instanceability(low_stats, args)
    threshold = float(args.instanceability_thresh)
    if low_mode == "dense":
        use_low = float(low_scores["size_score"]) < threshold
        reason = "tiny-proposal-recall" if use_low else "dense-precision"
    else:
        use_low = float(low_scores["sparsity_score"]) >= 1.0 - threshold
        reason = "scarce-proposal-recall" if use_low else "sparse-precision"
    selected = DEFAULT_CONF_LOW if use_low else DEFAULT_CONF_HIGH
    return selected, reason, low_mode, low_scores


# ===================== CLI(= dual track 参数 + --auto-mode 三件套) =====================


def auto_select_mode(
    processor,
    pairs,
    prompts,
    args,
    log: str = "",
    state_cache: dict[tuple[str, str], tuple[dict, dict]] | None = None,
) -> str:
    """TRACE selector: SAM3 text-prototype thing/stuff + dataset-level geometry."""
    cls = prompts[0]
    ts, sim_thing, sim_stuff, margin = classify_thing_stuff_text_proto(processor, cls, args)
    _, _, proto_sim = _get_text_prototypes(processor, args)

    if ts == "stuff":
        args._aps_sample_count = 0
        conf_tag = ""
        if bool(args.auto_conf):
            args.conf = DEFAULT_CONF_LOW
            processor.set_confidence_threshold(args.conf)
            conf_tag = f"; conf={args.conf:.2f}(stuff-recall)"
        args.no_sparse = False
        args.fuse_mode = "union"
        return (f"text-proto: stuff -> union "
                f"(sim_thing={sim_thing:.4f}, sim_stuff={sim_stuff:.4f}, "
                f"margin={margin:+.4f}, proto_sim={proto_sim:.4f}){conf_tag}")

    args._aps_sample_count = len(_uniform_sample_pairs(pairs, int(args.auto_sample)))
    conf_tag = ""
    if bool(args.auto_conf):
        probe = estimate_conf_operating_points(
            processor, pairs, prompts, args, state_cache=state_cache)
        selected_conf, conf_reason, probe_mode, probe_scores = select_dataset_conf(probe, args)
        args.conf = float(selected_conf)
        processor.set_confidence_threshold(args.conf)
        stats = (probe["stats_low"] if args.conf == DEFAULT_CONF_LOW
                 else probe["stats_high"])
        conf_tag = (f"; conf={args.conf:.2f}({conf_reason}, probe={probe_mode}, "
                    f"probe_size={probe_scores['size_score']:.3f}, "
                    f"probe_sparsity={probe_scores['sparsity_score']:.3f}, "
                    f"keep35={probe['high_retention']:.3f})")
    else:
        stats = estimate_instanceability(
            processor, pairs, prompts, args, state_cache=state_cache)
    mode, reason, scores = select_thing_mode_from_instanceability(stats, args)
    if mode == "dense":
        args.no_sparse = True
        sub = f"dense({reason})"
    else:
        args.no_sparse = False
        args.fuse_mode = "sparse"
        sub = f"sparse({reason})"
    return (f"text-proto: thing "
            f"(sim_thing={sim_thing:.4f}, sim_stuff={sim_stuff:.4f}, "
            f"margin={margin:+.4f}, proto_sim={proto_sim:.4f}); "
            f"inst_score={scores['instanceability']:.3f}, "
            f"size={scores['size_score']:.3f}, "
            f"sparsity={scores['sparsity_score']:.3f}, "
            f"count/img={stats['count_per_img']:.1f}, "
            f"relarea_med={stats['relarea_med']:.5f}, "
            f"thr(inst>={float(args.instanceability_thresh):.2f}, "
            f"tau_area={float(args.tau_area):.4f}, "
            f"tau_count={float(args.tau_count):.1f}){conf_tag} -> {sub}")


def _distributed_auto_select(
    processor,
    pairs,
    prompts,
    args,
    out_dir: Path,
    rank: int,
    world_size: int,
    log: str,
    state_cache: dict[tuple[str, str], tuple[dict, dict]],
) -> str:
    """Run APS on rank 0 once and broadcast its decision through shared storage.

    Rank 0 keeps CPU copies of the sampled image-backbone states. The uniformly
    sampled pairs are later assigned to rank 0 for formal prediction, so those
    backbone forwards are reused instead of repeated or transferred across
    processes.
    """
    if world_size <= 1:
        return auto_select_mode(
            processor, pairs, prompts, args, log,
            state_cache=None if bool(args.decide_only) else state_cache)

    run_id = os.environ.get("_TRACE_RUN_ID")
    if not run_id:
        raise RuntimeError("Distributed APS requires _TRACE_RUN_ID from the parent process.")
    decision_path = out_dir / f"trace_aps_decision_{run_id}.json"

    if rank == 0:
        try:
            tag = auto_select_mode(
                processor, pairs, prompts, args, log,
                state_cache=None if bool(args.decide_only) else state_cache)
            payload = {
                "run_id": run_id,
                "prompt": prompts[0] if prompts else "",
                "tag": tag,
                "no_sparse": bool(args.no_sparse),
                "fuse_mode": str(args.fuse_mode),
                "conf": float(args.conf),
                "sample_count": int(getattr(args, "_aps_sample_count", 0)),
                "rank": 0,
            }
        except Exception as exc:
            _atomic_write_json(decision_path, {
                "run_id": run_id,
                "error": f"{type(exc).__name__}: {exc}",
            })
            raise
        _atomic_write_json(decision_path, payload)
        print(f"{log}[auto] rank 0 published APS decision; "
              f"cached_states={len(state_cache)} sample_count={payload['sample_count']}")
        return tag

    deadline = time.monotonic() + 1800.0
    while not decision_path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for rank-0 APS decision: {decision_path}")
        time.sleep(0.1)
    payload = json.loads(decision_path.read_text(encoding="utf-8"))
    if payload.get("run_id") != run_id:
        raise RuntimeError(f"Stale APS decision file: {decision_path}")
    tag = _apply_aps_payload(args, payload)
    processor.set_confidence_threshold(float(args.conf))
    print(f"{log}[auto] reused rank-0 APS decision from {decision_path.name}")
    return tag


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="TRACE: dual track 双轨融合 + SAM3 text-prototype thing/stuff × 几何 regime 选择。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--config", "-c", type=str, default=None,
                   help="数据集/类别配置 JSON;其中超参作默认值,CLI 显式传参优先。")
    p.add_argument("--img-a", "-a", type=str, default=None, help="前时相 T1:单图或目录")
    p.add_argument("--img-b", "-b", type=str, default=None, help="后时相 T2:单图或目录")
    p.add_argument("--prompt", type=str, default=None,
                   help="目标类别文本;'|' 分隔做响应场 ensemble(实例/CTR/自动判型用首短语)。")
    p.add_argument("--direction", type=str, default="both", choices=["both", "appear", "disappear"])
    p.add_argument("--gt", type=str, default=None, help="变化 GT(可选,单对模式直接打 P/R/F1/IoU)")

    # ---- TRACE 自动 regime 选择 ----
    p.add_argument("--auto-mode", action="store_true",
                   help="按 SAM3 text-prototype 判断 thing/stuff, 再用 area/count instanceability 自动选 "
                        "sparse/dense/union;覆盖 --fuse-mode/--no-sparse 与 config。")
    p.add_argument("--auto-conf", action="store_true",
                   help="与 --auto-mode 联用:从同一次 APS proposal 几何统计中选择数据集级 "
                        "conf=0.15/0.35;不运行双轨探测。")
    p.add_argument("--decide-only", action="store_true",
                   help="仅打印 --auto-mode 的决策后退出,不跑主循环(快速核对模式;多卡安全)。")
    p.add_argument("--auto-sample", type=int, default=DEFAULT_AUTO_SAMPLE,
                   help="--auto-mode 从排序后的数据集均匀采样的图像对数(仅 thing 需要;默认 10)。")
    p.add_argument("--tau-area", type=float, default=DEFAULT_TAU_AREA,
                   help="TRACE instanceability 的面积尺度项。")
    p.add_argument("--tau-count", type=float, default=DEFAULT_TAU_COUNT,
                   help="TRACE instanceability 的实例数量尺度项。")
    p.add_argument("--instanceability-thresh", type=float, default=DEFAULT_INSTANCEABILITY_THRESH,
                   help="TRACE: instanceability score ≥ 此值→sparse,否则 dense。")
    p.add_argument("--proto-anchor-json", type=str, default=DEFAULT_PROTO_ANCHOR_JSON,
                   help="TRACE text-prototype selector 的 thing/stuff anchor JSON。")

    # 融合方式 + 稀疏主轨(默认值 = sparse track 验证过的)
    p.add_argument("--fuse-mode", type=str, default="union",
                   choices=["union", "sparse"],
                   help="union=双轨并集;sparse=纯稀疏轨。"
                        "(--auto-mode 时此项被自动决策覆盖)")
    p.add_argument("--no-sparse", action="store_true", help="关稀疏轨(== 纯 dense track;--auto-mode 时被覆盖)")
    p.add_argument("--no-ctr", action="store_true", help="稀疏主轨跳过 CTR 阶段(消融)")
    p.add_argument("--feat-unchanged-thr", type=float, default=0.6,
                   help="XOR 连通域 vis_sim 均值 ≥ 此值整块剔除(sparse track 默认 0.6)")
    p.add_argument("--ctr-iou-thr", type=float, default=0.9, help="CTR 召回 IoU ≥ 此值判伪变化(默认 0.9)")
    p.add_argument("--ctr-max-blobs", type=int, default=64, help="单方向最多 CTR 验证候选数(默认 64)")
    p.add_argument("--iou-match-thr", type=float, default=0.3, help="阶段3 图斑级 IoU 匹配阈值(默认 0.3)")
    p.add_argument("--no-iou-align", action="store_true", help="关阶段3 IoU 残差兜底(消融)")

    # DataLoader 批量
    p.add_argument("--batch-size", type=int, default=4, help="每批多少**对**(默认 4=8 图/批;0=串行)")
    p.add_argument("--num-workers", type=int, default=4, help="DataLoader CPU 预取进程数(默认 4)")

    # SAM3
    p.add_argument("--sam-ckpt", type=str,
                   default="./checkpoints/sam3.pt", help="Path to the local SAM3 checkpoint (.pt).")
    p.add_argument("--conf", type=float, default=0.35,
                   help="SAM3 instance confidence (default 0.35; dataset configs may set 0.15).")
    p.add_argument("--out-dir", "-o", type=str, default="./demo_v19_out")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--gpu", type=int, default=None, metavar="ID")
    p.add_argument("--gpus", type=str, default=None, help="多卡列表如 '0,1,2,3';批量目录模式自动 spawn worker")

    # 稠密轨决策(= dense track,原样)
    p.add_argument("--tau-region", type=float, default=0.12)
    p.add_argument("--min-area", type=int, default=64)
    p.add_argument("--no-dense-visual-support", action="store_true",
                   help="Ablation: replace response_gain*(1-vis_sim) by response_gain.")
    p.add_argument("--no-dense-score-gate", action="store_true",
                   help="Ablation: bypass the dense region score threshold.")
    p.add_argument("--veto-cover", type=float, default=0.6)
    p.add_argument("--ctr-box-dilation", type=float, default=1.2, help="CTR bbox 膨胀系数(默认 1.2)")

    feat_ms = p.add_mutually_exclusive_group()
    feat_ms.add_argument("--feat-multiscale", dest="feat_multiscale", action="store_true")
    feat_ms.add_argument("--no-feat-multiscale", dest="feat_multiscale", action="store_false")
    p.set_defaults(feat_multiscale=True)
    return p.parse_args()


def main() -> None:
    """TRACE inference with cached APS states and one rank-0 selector decision."""
    args = parse_args()
    args = dual_track._load_config_into_args(args)
    if args.auto_conf and not args.auto_mode:
        raise ValueError("--auto-conf requires --auto-mode.")

    is_worker = "_TRACE_RANK" in os.environ
    if not is_worker:
        if args.gpus is not None and str(args.gpus).strip() != "":
            os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpus).strip()
        elif args.gpu is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(int(args.gpu))
    cvd_raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpu_ids = [g.strip() for g in cvd_raw.split(",") if g.strip()]

    if not args.img_a or not args.img_b:
        raise ValueError("缺少输入路径:请在 --config 里写 img_a/img_b,或用 -a/-b 传入。")
    pa = Path(args.img_a).expanduser().resolve()
    pb = Path(args.img_b).expanduser().resolve()
    if not pa.exists() or not pb.exists():
        raise FileNotFoundError(f"路径不存在: {pa} 或 {pb}")
    if pa.is_dir() != pb.is_dir():
        raise ValueError("-a 与 -b 必须同为目录或同为图像文件。")
    batch_mode = pa.is_dir()

    if not is_worker and len(gpu_ids) > 1 and batch_mode:
        sys.exit(sparse_track._spawn_workers_and_wait(gpu_ids, "[TRACE]"))
    if not is_worker and len(gpu_ids) > 1 and not batch_mode:
        print(f"[TRACE][WARN] 多卡但单对模式无法并行;只用 GPU {gpu_ids[0]}")
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids[0]

    if is_worker:
        rk = int(os.environ["_TRACE_RANK"])
        ws = int(os.environ["_TRACE_WORLD_SIZE"])
        if ws < 1 or rk < 0 or rk >= ws:
            raise ValueError(f"非法 worker rank/world_size: rk={rk} ws={ws}")
    else:
        rk, ws = 0, 1
    log = "[TRACE]" if ws == 1 else f"[TRACE][r{rk}/{ws}]"

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    prompts = dense_response._split_prompts(args.prompt)
    if not prompts:
        raise ValueError("--prompt 不能为空")

    initial_conf = DEFAULT_CONF_LOW if args.auto_conf else float(args.conf)
    conf_tag = (f"auto[{DEFAULT_CONF_LOW},{DEFAULT_CONF_HIGH}]"
                if args.auto_conf else str(args.conf))
    print(f"{log} device={device} ckpt={args.sam_ckpt} conf={conf_tag} CVD={cvd_raw!r}")
    print(f"{log} prompt={prompts} direction={args.direction} tau={args.tau_region} "
          f"auto_mode={args.auto_mode} (fuse={args.fuse_mode} no_sparse={args.no_sparse} 待定)")

    model = build_sam3_image_model(
        bpe_path=None, device=device, eval_mode=True, checkpoint_path=args.sam_ckpt,
        load_from_HF=False, enable_segmentation=True, enable_inst_interactivity=False,
        compile=False,
    )
    processor = Sam3Processor(model, device=device, confidence_threshold=initial_conf)

    aps_state_cache: dict[tuple[str, str], tuple[dict, dict]] = {}

    def _log_final_mode():
        sparse_tag = ("OFF(=纯dense track)" if args.no_sparse else
                      f"sparse track三段[vis<{args.feat_unchanged_thr} → "
                      f"{'CTR_OFF' if args.no_ctr else f'CTR(iou≥{args.ctr_iou_thr})'} → "
                      f"{'IoU残差OFF' if args.no_iou_align else f'IoU残差({args.iou_match_thr})'}]")
        print(f"{log} 最终模式: conf={args.conf} fuse={args.fuse_mode} "
              f"no_sparse={args.no_sparse} | 稀疏主轨={sparse_tag}")

    # ---------- 单对 ----------
    if not batch_mode:
        if args.auto_mode:
            tag = _distributed_auto_select(
                processor, [(pa, pb)], prompts, args, out_dir,
                rk, ws, log, aps_state_cache)
            print(f"{log}[auto] '{prompts[0]}': {tag}")
        _log_final_mode()
        if args.decide_only:
            return
        cached = aps_state_cache.pop(_pair_cache_key((pa, pb)), None)
        if cached is None:
            out = dual_track._forward_one_pair_dual_track(
                processor, pa, pb, args, prompts)
        else:
            state_a = _state_tree_to_device(cached[0], processor.device)
            state_b = _state_tree_to_device(cached[1], processor.device)
            out = dual_track._forward_states_dual_track(
                processor, state_a, state_b, args, prompts)
            print(f"{log}[auto] reused cached backbone state for {pa.name}")
        final01 = out["final01"]
        dense_response._save_gray(out_dir / f"{pa.stem}_r1.png", out["r1"])
        dense_response._save_gray(out_dir / f"{pa.stem}_r2.png", out["r2"])
        dense_response._save_gray(out_dir / f"{pa.stem}_vis_sim.png", out["vis_sim"])
        dense_response._save_gray(out_dir / f"{pa.stem}_score.png", out["score"])
        cv2.imwrite(str(out_dir / f"{pa.stem}_dense.png"), out["dense01"] * 255)
        cv2.imwrite(str(out_dir / f"{pa.stem}_sparse.png"), out["sparse01"] * 255)
        cv2.imwrite(str(out_dir / f"{pa.stem}_final.png"), final01 * 255)
        msg = (f"{log}[diag] inst_a={out['n_inst_a']} inst_b={out['n_inst_b']} {out['stats']} "
               f"change_ratio={float(final01.mean()):.4f}")
        if args.gt:
            gp = Path(args.gt).expanduser().resolve()
            if gp.exists():
                gt = (np.asarray(Image.open(gp).convert("L")) > 127).astype(np.uint8)
                if gt.shape != final01.shape:
                    gt = cv2.resize(gt, (out["w0"], out["h0"]), interpolation=cv2.INTER_NEAREST)
                tp = int((final01 & gt).sum()); fp = int((final01 & (1 - gt)).sum())
                fn = int(((1 - final01) & gt).sum())
                pr = tp / (tp + fp + 1e-9); rc = tp / (tp + fn + 1e-9)
                f1 = 2 * pr * rc / (pr + rc + 1e-9)
                msg += (f" | gt_ratio={gt.mean():.4f} P={100*pr:.2f} R={100*rc:.2f} "
                        f"F1={100*f1:.2f} IoU={100*tp/(tp+fp+fn+1e-9):.2f}")
        print(msg + f" → {out_dir}")
        return

    # ---------- 批量 ----------
    pairs_full = sparse_track._list_paired_image_paths(pa, pb)
    if args.auto_mode:
        tag = _distributed_auto_select(
            processor, pairs_full, prompts, args, out_dir,
            rk, ws, log, aps_state_cache)
        print(f"{log}[auto] '{prompts[0]}': {tag}")
    _log_final_mode()
    if args.decide_only:
        return

    # APS states live in rank 0. Reserve the deterministic uniform sample for
    # rank 0 and shard all remaining pairs, so every pair is predicted once.
    aps_sample_count = int(getattr(args, "_aps_sample_count", 0)) if args.auto_mode else 0
    if ws > 1 and aps_sample_count > 0:
        sampled_pairs = _uniform_sample_pairs(pairs_full, aps_sample_count)
        sampled_keys = {_pair_cache_key(pair) for pair in sampled_pairs}
        reserved = sampled_pairs if rk == 0 else []
        remaining = [pair for pair in pairs_full if _pair_cache_key(pair) not in sampled_keys]
        pairs = reserved + remaining[rk::ws]
    else:
        pairs = pairs_full[rk::ws] if ws > 1 else pairs_full
    bs = int(args.batch_size)
    mode_tag = f"DataLoader bs={bs}(对)×2图 workers={args.num_workers}" if bs > 0 else "串行"
    if ws > 1:
        print(f"{log} 批量[{mode_tag}]: 全量 {len(pairs_full)} 对 → 本 rank {len(pairs)} 对 "
              f"(stride={ws}, offset={rk}) → {out_dir}")
    else:
        print(f"{log} 批量[{mode_tag}]: {len(pairs)} 对 → {out_dir}")
    n_ok = n_fail = n_empty = 0
    n_sparse_px = 0
    n_aps_cache_reused = 0
    t0 = time.perf_counter()

    def _emit(name: str, out: dict) -> None:
        nonlocal n_ok, n_empty, n_sparse_px
        final01 = out["final01"]
        cv2.imwrite(str(out_dir / name), final01 * 255)
        n_ok += 1
        n_sparse_px += int(out["sparse01"].sum())
        if not np.any(final01):
            n_empty += 1

    def _forward_pair_with_cache(pair: tuple[Path, Path]) -> dict:
        nonlocal n_aps_cache_reused
        cached = aps_state_cache.pop(_pair_cache_key(pair), None)
        if cached is None:
            return dual_track._forward_one_pair_dual_track(
                processor, pair[0], pair[1], args, prompts)
        state_a = _state_tree_to_device(cached[0], processor.device)
        state_b = _state_tree_to_device(cached[1], processor.device)
        n_aps_cache_reused += 1
        return dual_track._forward_states_dual_track(
            processor, state_a, state_b, args, prompts)

    if bs > 0:
        from . import batch_loader as obl
        from torch.utils.data import DataLoader
        cached_pairs = [pair for pair in pairs if _pair_cache_key(pair) in aps_state_cache]
        uncached_pairs = [pair for pair in pairs if _pair_cache_key(pair) not in aps_state_cache]
        pbar = (tqdm(total=len(pairs), desc=f"TRACE r{rk}/{ws}" if ws > 1 else "TRACE",
                     unit="pair", position=rk if ws > 1 else 0, leave=True,
                     dynamic_ncols=True) if tqdm is not None else None)

        for pair in cached_pairs:
            try:
                out = _forward_pair_with_cache(pair)
                _emit(pair[0].name, out)
            except Exception as err:
                n_fail += 1
                m = f"[Error] cached APS pair {pair[0].name}: {type(err).__name__}: {err}"
                tqdm.write(m) if tqdm else print(m)
            if pbar:
                pbar.update(1)
                pbar.set_postfix(ok=n_ok, fail=n_fail, empty=n_empty, refresh=True)

        if uncached_pairs:
            ds = obl.PairDataset(uncached_pairs, processor.transform)
            dl = DataLoader(ds, batch_size=bs, num_workers=int(args.num_workers),
                            collate_fn=obl.collate_pairs, pin_memory=True, shuffle=False)
            for imgs, metas in dl:
                imgs = imgs.to(device, non_blocking=True)
                try:
                    pair_states = obl.backbone_states_for_pairs(processor.model, imgs, metas)
                except Exception as err:
                    n_fail += len(metas)
                    m = f"[Error] batch of {len(metas)} pairs: {type(err).__name__}: {err}"
                    tqdm.write(m) if tqdm else print(m)
                    if pbar:
                        pbar.update(len(metas))
                    continue
                for (sa, sb), meta in zip(pair_states, metas):
                    try:
                        out = dual_track._forward_states_dual_track(
                            processor, sa, sb, args, prompts)
                        _emit(meta["name"], out)
                    except Exception as err:
                        n_fail += 1
                        m = f"[Error] {meta['name']}: {type(err).__name__}: {err}"
                        tqdm.write(m) if tqdm else print(m)
                if pbar:
                    pbar.update(len(metas))
                    pbar.set_postfix(ok=n_ok, fail=n_fail, empty=n_empty, refresh=True)
        if pbar:
            pbar.close()
    else:
        if tqdm is not None and ws == 1:
            pbar = tqdm(pairs, desc="TRACE", unit="pair", dynamic_ncols=True)
        elif tqdm is not None:
            pbar = tqdm(pairs, desc=f"TRACE r{rk}/{ws}", unit="pair", position=rk, leave=True, dynamic_ncols=True)
        else:
            pbar = pairs
        for ipa, ipb in pbar:
            try:
                out = _forward_pair_with_cache((ipa, ipb))
                _emit(ipa.name, out)
            except Exception as err:
                n_fail += 1
                m = f"[Error] 跳过 {ipa.name}: {type(err).__name__}: {err}"
                tqdm.write(m) if tqdm else print(m)
                continue
            if tqdm:
                pbar.set_postfix(ok=n_ok, fail=n_fail, empty=n_empty, refresh=True)
    print(f"{log} 批量完成: 本 rank ok={n_ok} fail={n_fail} empty={n_empty} "
          f"(全量 {len(pairs_full)}) sparse_px={n_sparse_px} "
          f"aps_cache_reused={n_aps_cache_reused} "
          f"用时 {time.perf_counter()-t0:.1f}s → {out_dir}")


if __name__ == "__main__":
    main()
