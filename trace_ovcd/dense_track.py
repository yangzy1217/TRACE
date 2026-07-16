#!/usr/bin/env python3
"""Dense-track reasoning with response scoring and cross-epoch veto checks."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


# import response_space 即链式拉起 dense_response/sparse_track(sparse_track 顶层在 import torch 前按 argv 设 CUDA_VISIBLE_DEVICES)
from . import response_space  # noqa: E402

sparse_track = response_space.sparse_track
dense_response = response_space.dense_response
torch = response_space.torch
np = response_space.np
cv2 = response_space.cv2
Image = response_space.Image
tqdm = sparse_track.tqdm
build_sam3_image_model = sparse_track.build_sam3_image_model
Sam3Processor = sparse_track.Sam3Processor


# ===================== dense track 区域决策(response-space mul 判据 + ①②③) =====================


def _union_bool(masks: list[np.ndarray], hw: tuple[int, int]) -> np.ndarray:
    out = np.zeros(hw, dtype=bool)
    for m in masks:
        out |= m
    return out


def _decide_dense_track(
    inst_a: list[np.ndarray],
    inst_b: list[np.ndarray],
    r1: np.ndarray,
    r2: np.ndarray,
    vis_sim: np.ndarray,
    *,
    direction: str,
    tau: float,
    min_area: int,
    veto_cover: float,
    visual_support: bool = True,
    score_gate: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Score same-epoch instance candidates and return accepted masks."""
    H, W = r1.shape
    gain = np.clip(r2 - r1, 0.0, 1.0)
    loss = np.clip(r1 - r2, 0.0, 1.0)
    app = (np.clip(1.0 - vis_sim, 0.0, 1.0)
           if visual_support else np.ones_like(vis_sim, dtype=np.float32))
    union_a = _union_bool(inst_a, (H, W))
    union_b = _union_bool(inst_b, (H, W))

    st = {k: 0 for k in ("inst_kept", "inst_veto", "inst_lowscore")}
    kept = np.zeros((H, W), dtype=np.uint8)

    def _veto(comp: np.ndarray, union_other: np.ndarray) -> bool:
        if veto_cover <= 0:
            return False
        a = int(comp.sum())
        return a > 0 and int((comp & union_other).sum()) / a >= veto_cover

    def _eval_inst(comp: np.ndarray, signal: np.ndarray, union_other: np.ndarray) -> None:
        if int(comp.sum()) < min_area:
            return
        if _veto(comp, union_other):
            st["inst_veto"] += 1
            return
        if score_gate and float(signal[comp].mean()) * float(app[comp].mean()) < tau:
            st["inst_lowscore"] += 1
            return
        st["inst_kept"] += 1
        kept[comp] = 1

    if direction in ("both", "appear"):
        for comp in inst_b:
            _eval_inst(comp, gain, union_a)
    if direction in ("both", "disappear"):
        for comp in inst_a:
            _eval_inst(comp, loss, union_b)

    if direction == "appear":
        resp = gain
    elif direction == "disappear":
        resp = loss
    else:
        resp = np.maximum(gain, loss)
    score_pixel = (resp * app).astype(np.float32)
    return kept, score_pixel, st


# ===================== 单对前向 =====================


@torch.inference_mode()
def _forward_one_pair_v11(
    processor: "Sam3Processor",
    path_a: Path,
    path_b: Path,
    args: argparse.Namespace,
    prompts: list[str],
) -> dict[str, object]:
    """实例候选 → vis_sim → 响应场 → dense-track 区域决策。"""
    pil_a, pil_b, h0, w0 = dense_response._load_pair_pils(path_a, path_b)
    inst_prompt = prompts[0] if prompts else ""

    _, inst_a, state_a = response_space._sam3_instances(processor, pil_a, inst_prompt, False)
    _, inst_b, state_b = response_space._sam3_instances(processor, pil_b, inst_prompt, False)

    vis_sim = response_space._build_vissim_debiased(
        state_a, state_b, (h0, w0), bool(args.feat_multiscale), None,
    )

    r1 = dense_response._dense_semantic_field(processor, state_a, prompts, "max")
    r2 = dense_response._dense_semantic_field(processor, state_b, prompts, "max")

    kept, score_pixel, st = _decide_dense_track(
        inst_a, inst_b, r1, r2, vis_sim,
        direction=str(args.direction),
        tau=float(args.tau_region),
        min_area=int(args.min_area),
        veto_cover=float(args.veto_cover),
        visual_support=not bool(getattr(args, "no_dense_visual_support", False)),
        score_gate=not bool(getattr(args, "no_dense_score_gate", False)),
    )

    final01 = (kept > 0).astype(np.uint8)
    final01 = dense_response._filter_min_area(final01, int(args.min_area))

    return {
        "h0": h0, "w0": w0, "pil_a": pil_a, "pil_b": pil_b,
        "r1": r1, "r2": r2, "vis_sim": vis_sim, "score": score_pixel,
        "n_inst_a": len(inst_a), "n_inst_b": len(inst_b), "stats": st,
        "final01": final01,
    }


# ===================== CLI =====================


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="TRACE dense track: region response scoring with cross-epoch veto.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--img-a", "-a", type=str, required=True, help="前时相 T1:单图或目录")
    p.add_argument("--img-b", "-b", type=str, required=True, help="后时相 T2:单图或目录")
    p.add_argument("--prompt", type=str, required=True,
                   help="目标类别文本;支持 '|' 分隔做响应场 ensemble(实例分割用首短语)")
    p.add_argument("--direction", type=str, default="both", choices=["both", "appear", "disappear"])
    p.add_argument("--gt", type=str, default=None, help="变化 GT(可选,单对模式直接打 P/R/F1/IoU)")

    # SAM3
    p.add_argument("--sam-ckpt", type=str,
                   default="./checkpoints/sam3.pt", help="Path to the local SAM3 checkpoint (.pt).")
    p.add_argument("--conf", type=float, default=0.35, help="Sam3Processor 置信度阈值(实例候选)")
    p.add_argument("--out-dir", "-o", type=str, default="./demo_v11_out")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--gpu", type=int, default=None, metavar="ID",
                   help="单卡指定(等价 CUDA_VISIBLE_DEVICES=ID,import 时即生效)")
    p.add_argument("--gpus", type=str, default=None,
                   help="多卡列表如 '0,1,2,3';批量目录模式自动 spawn worker 数据并行(同 sparse track/response-space)")

    # 决策(response-space 判据,mul 固定;tau 默认取 response-space 在 WHU 的已验证最优)
    p.add_argument("--tau-region", type=float, default=0.12,
                   help="区域分阈值 mean(ReLU(Δr))·mean(1-vis_sim)(默认 0.12 = response-space WHU 最优)")
    p.add_argument("--min-area", type=int, default=64)
    p.add_argument("--no-dense-visual-support", action="store_true",
                   help="Ablation: replace response_gain*(1-vis_sim) by response_gain.")
    p.add_argument("--no-dense-score-gate", action="store_true",
                    help="Ablation: bypass the region score threshold for dense candidates.")

    # ② 实例级跨期否决
    p.add_argument("--veto-cover", type=float, default=0.6,
                   help="候选被对侧实例并集覆盖 ≥ 此比例则否决为伪变化(默认 0.6;0=关)")
    feat_ms = p.add_mutually_exclusive_group()
    feat_ms.add_argument("--feat-multiscale", dest="feat_multiscale", action="store_true")
    feat_ms.add_argument("--no-feat-multiscale", dest="feat_multiscale", action="store_false")
    p.set_defaults(feat_multiscale=True)
    return p.parse_args()


def main() -> None:
    """多卡数据并行同 sparse track/response-space(复用 sparse_track._spawn_workers_and_wait;worker 跑 pairs[rk::ws])。"""
    args = parse_args()

    is_worker = "_TRACE_RANK" in os.environ
    if not is_worker:
        if args.gpus is not None and str(args.gpus).strip() != "":
            os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpus).strip()
        elif args.gpu is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(int(args.gpu))
    cvd_raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpu_ids = [g.strip() for g in cvd_raw.split(",") if g.strip()]

    pa = Path(args.img_a).expanduser().resolve()
    pb = Path(args.img_b).expanduser().resolve()
    if not pa.exists() or not pb.exists():
        raise FileNotFoundError(f"路径不存在: {pa} 或 {pb}")
    if pa.is_dir() != pb.is_dir():
        raise ValueError("-a 与 -b 必须同为目录或同为图像文件。")
    batch_mode = pa.is_dir()

    if not is_worker and len(gpu_ids) > 1 and batch_mode:
        sys.exit(sparse_track._spawn_workers_and_wait(gpu_ids, "[TRACE-Dense]"))
    if not is_worker and len(gpu_ids) > 1 and not batch_mode:
        print(f"[TRACE-Dense][WARN] 多卡但单对模式无法并行;只用 GPU {gpu_ids[0]}")
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids[0]

    if is_worker:
        rk = int(os.environ["_TRACE_RANK"])
        ws = int(os.environ["_TRACE_WORLD_SIZE"])
        if ws < 1 or rk < 0 or rk >= ws:
            raise ValueError(f"非法 worker rank/world_size: rk={rk} ws={ws}")
    else:
        rk, ws = 0, 1
    log = "[TRACE-Dense]" if ws == 1 else f"[TRACE-Dense][r{rk}/{ws}]"

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    prompts = dense_response._split_prompts(args.prompt)
    if not prompts:
        raise ValueError("--prompt 不能为空")

    print(f"{log} device={device} ckpt={args.sam_ckpt} conf={args.conf} CVD={cvd_raw!r}")
    print(f"{log} prompt={prompts} direction={args.direction} tau={args.tau_region} min_area={args.min_area}")
    print(f"{log} veto_cover={args.veto_cover} visual_support="
          f"{'OFF' if args.no_dense_visual_support else 'ON'} score_gate="
          f"{'OFF' if args.no_dense_score_gate else 'ON'}")

    model = build_sam3_image_model(
        bpe_path=None, device=device, eval_mode=True, checkpoint_path=args.sam_ckpt,
        load_from_HF=False, enable_segmentation=True, enable_inst_interactivity=False,
        compile=False,
    )
    processor = Sam3Processor(model, device=device, confidence_threshold=args.conf)

    # ---------- 单对 ----------
    if not batch_mode:
        out = _forward_one_pair_v11(processor, pa, pb, args, prompts)
        final01 = out["final01"]
        dense_response._save_gray(out_dir / f"{pa.stem}_r1.png", out["r1"])
        dense_response._save_gray(out_dir / f"{pa.stem}_r2.png", out["r2"])
        dense_response._save_gray(out_dir / f"{pa.stem}_vis_sim.png", out["vis_sim"])
        dense_response._save_gray(out_dir / f"{pa.stem}_score.png", out["score"])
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

    # ---------- 批量(多卡:每 rank 跑 pairs_full[rk::ws]) ----------
    pairs_full = sparse_track._list_paired_image_paths(pa, pb)
    pairs = pairs_full[rk::ws] if ws > 1 else pairs_full
    if ws > 1:
        print(f"{log} 批量: 全量 {len(pairs_full)} 对 → 本 rank {len(pairs)} 对 "
              f"(stride={ws}, offset={rk}) → {out_dir}")
    else:
        print(f"{log} 批量: {len(pairs)} 对;仅写与 -a 同名 final 掩膜 → {out_dir}")
    n_ok = n_fail = n_empty = 0
    t0 = time.perf_counter()
    if tqdm is not None and ws == 1:
        pbar = tqdm(pairs, desc="dense track", unit="pair", dynamic_ncols=True)
    elif tqdm is not None:
        pbar = tqdm(pairs, desc=f"dense track r{rk}/{ws}", unit="pair", position=rk, leave=True, dynamic_ncols=True)
    else:
        pbar = pairs
    for ipa, ipb in pbar:
        try:
            out = _forward_one_pair_v11(processor, ipa, ipb, args, prompts)
            final01 = out["final01"]
        except Exception as err:
            n_fail += 1
            m = f"[Error] 跳过 {ipa.name}: {type(err).__name__}: {err}"
            tqdm.write(m) if tqdm else print(m)
            continue
        cv2.imwrite(str(out_dir / ipa.name), final01 * 255)
        n_ok += 1
        if not np.any(final01):
            n_empty += 1
        if tqdm:
            pbar.set_postfix(ok=n_ok, fail=n_fail, empty=n_empty, refresh=True)
    print(f"{log} 批量完成: 本 rank ok={n_ok} fail={n_fail} empty={n_empty} "
          f"(全量 {len(pairs_full)}) "
          f"用时 {time.perf_counter()-t0:.1f}s → {out_dir}")


if __name__ == "__main__":
    main()
