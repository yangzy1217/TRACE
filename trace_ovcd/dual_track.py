#!/usr/bin/env python3
"""Two-track TRACE fusion over sparse and dense change candidates."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


# import dense_track 链式拉起 response_space/dense_response/sparse_track(sparse_track 顶层在 import torch 前按 argv 设 CUDA_VISIBLE_DEVICES)
from . import dense_track  # noqa: E402

response_space = dense_track.response_space
dense_response = dense_track.dense_response
sparse_track = dense_track.sparse_track
torch = dense_track.torch
np = dense_track.np
cv2 = dense_track.cv2
Image = dense_track.Image
tqdm = sparse_track.tqdm
build_sam3_image_model = dense_track.build_sam3_image_model
Sam3Processor = dense_track.Sam3Processor


# ===================== 稀疏轨(sparse track 的 XOR + vis_sim + CTR,方向化) =====================


@torch.inference_mode()
def _refresh_text(processor: "Sam3Processor", state: dict, prompt: str) -> None:
    """把 state 缓存的 language_features 刷回目标短语(响应场 ensemble 会把缓存换成
    bank 末词;只跑 text encoder,backbone 不动)。"""
    text_outputs = processor.model.backbone.forward_text([prompt], device=processor.device)
    state["backbone_out"].update(text_outputs)


@torch.inference_mode()
def _instances_from_state(
    processor: "Sam3Processor",
    state: dict,
    prompt: str,
) -> tuple[np.ndarray, list[np.ndarray], dict]:
    """Run the text branch on a cached image state and return all instances."""
    state = processor.set_text_prompt(prompt, state)
    h = int(state["original_height"])
    w = int(state["original_width"])
    masks = state.get("masks")
    union_b = np.zeros((h, w), dtype=bool)
    inst: list[np.ndarray] = []
    n = 0
    if masks is not None:
        n = int(masks.shape[0]) if torch.is_tensor(masks) else len(masks)
    if n > 0:
        for i in range(n):
            m = sparse_track._to_numpy_mask(masks, i).astype(bool)
            inst.append(m)
            union_b |= m
    return union_b.astype(np.uint8), inst, state


@torch.inference_mode()
def _forward_one_pair_dual_track(
    processor: "Sam3Processor",
    path_a: Path,
    path_b: Path,
    args: argparse.Namespace,
    prompts: list[str],
) -> dict[str, object]:
    """串行入口:set_image ×2 后走状态版核心(与批量路径共用同一套逻辑)。"""
    pil_a, pil_b, _, _ = dense_response._load_pair_pils(path_a, path_b)
    state_a = processor.set_image(pil_a)
    state_b = processor.set_image(pil_b)
    return _forward_states_dual_track(processor, state_a, state_b, args, prompts)


@torch.inference_mode()
def _forward_states_dual_track(
    processor: "Sam3Processor",
    state_a: dict,
    state_b: dict,
    args: argparse.Namespace,
    prompts: list[str],
) -> dict[str, object]:
    """状态版核心:一次前向喂两轨(稠密 = dense_track._decide_dense_track;稀疏 = XOR+vis_sim+CTR;并集)。"""
    h0 = int(state_a["original_height"])
    w0 = int(state_a["original_width"])
    inst_prompt = prompts[0] if prompts else ""

    union_a, inst_a, state_a = _instances_from_state(processor, state_a, inst_prompt)
    union_b, inst_b, state_b = _instances_from_state(processor, state_b, inst_prompt)

    vis_sim = response_space._build_vissim_debiased(
        state_a, state_b, (h0, w0), bool(args.feat_multiscale), None,
    )

    r1 = dense_response._dense_semantic_field(processor, state_a, prompts, "max")
    r2 = dense_response._dense_semantic_field(processor, state_b, prompts, "max")

    # ---- 稠密轨(= dense track) ----
    kept, score_pixel, st = dense_track._decide_dense_track(
        inst_a, inst_b, r1, r2, vis_sim,
        direction=str(args.direction),
        tau=float(args.tau_region),
        min_area=int(args.min_area),
        veto_cover=float(args.veto_cover),
        visual_support=not bool(getattr(args, "no_dense_visual_support", False)),
        score_gate=not bool(getattr(args, "no_dense_score_gate", False)),
    )
    dense01 = (kept > 0).astype(np.uint8)
    dense01 = dense_response._filter_min_area(dense01, int(args.min_area))

    # ---- 稀疏轨(完整 sparse track:XOR → vis_sim → CTR → IoU 残差) ----
    st["sparse_ctr_fa"] = 0
    sparse01 = np.zeros((h0, w0), dtype=np.uint8)
    ma = union_a.astype(bool)
    mb = union_b.astype(bool)

    if args.no_sparse:
        final01 = dense01.copy()                # 消融:纯 dense track
    else:
        # sparse track 阶段1:XOR 连通域内 vis_sim 均值高 → 整块剔除
        direction = str(args.direction)
        if direction == "appear":
            change_xor = (~ma & mb).astype(np.uint8)
        elif direction == "disappear":
            change_xor = (ma & ~mb).astype(np.uint8)
        else:
            change_xor = (ma ^ mb).astype(np.uint8)
        feat_kept, _ = sparse_track._remove_xor_components_by_feature(
            change_xor, vis_sim, float(args.feat_unchanged_thr), int(args.min_area))

        # sparse track 阶段2:CTR text+box 反验证(appeared 查 T1,disappeared 查 T2)
        if args.no_ctr:
            ctr_kept = feat_kept
        else:
            _refresh_text(processor, state_a, inst_prompt)
            _refresh_text(processor, state_b, inst_prompt)
            fk = feat_kept.astype(bool)
            fa_total = np.zeros((h0, w0), dtype=np.uint8)
            for px, state_other in (((fk & ~ma & mb).astype(np.uint8), state_a),
                                    ((fk & ma & ~mb).astype(np.uint8), state_b)):
                if not np.any(px):
                    continue
                blobs = sparse_track._extract_blobs_with_bbox(
                    px, int(args.min_area),
                    int(args.ctr_max_blobs) if args.ctr_max_blobs and args.ctr_max_blobs > 0 else None)
                if not blobs:
                    continue
                fa, recs, _ = sparse_track._ctr_reprompt_blobs(
                    processor, state_other, blobs, (h0, w0),
                    float(args.ctr_box_dilation), float(args.ctr_iou_thr), "text+box")
                fa_total |= fa
                st["sparse_ctr_fa"] += sum(1 for r in recs if r.get("verified_false_alarm"))
            ctr_kept, _ = sparse_track._apply_ctr_to_xor_components(feat_kept, fa_total)

        # sparse track 阶段3:图斑级 IoU 匹配残差兜底
        if args.no_iou_align:
            sparse01 = (ctr_kept > 0).astype(np.uint8)
        else:
            matched_same, _, _, _ = sparse_track._matched_blobs_union_iou(
                union_a, union_b, float(args.iou_match_thr), int(args.min_area))
            x = (ctr_kept > 0).astype(np.uint8)
            if np.any(matched_same):
                num, labels = cv2.connectedComponents(x)
                keep = np.zeros_like(x)
                t = matched_same.astype(bool)
                for i in range(1, num):
                    comp = labels == i
                    if not np.any(comp & t):
                        keep[comp] = 1
                sparse01 = keep
            else:
                sparse01 = x

        if str(args.fuse_mode) == "sparse":
            # 底盘保真校验:纯主轨,应复现 sparse track 数字
            final01 = (sparse01 > 0).astype(np.uint8)
        else:
            final01 = ((sparse01 | dense01) > 0).astype(np.uint8)

    final01 = dense_response._filter_min_area(final01, int(args.min_area))

    return {
        "h0": h0, "w0": w0,
        "r1": r1, "r2": r2, "vis_sim": vis_sim, "score": score_pixel,
        "dense01": dense01, "sparse01": sparse01,
        "n_inst_a": len(inst_a), "n_inst_b": len(inst_b), "stats": st,
        "final01": final01,
    }


# ===================== CLI =====================


def _explicit_cli_dests() -> set:
    """扫 sys.argv 找出用户显式传了哪些 --flag(用于让 CLI 覆盖 config)。"""
    dests = set()
    for tok in sys.argv[1:]:
        if tok.startswith("--"):
            dests.add(tok[2:].split("=")[0].replace("-", "_"))
        elif tok.startswith("-") and len(tok) >= 2 and not tok[1].isdigit():
            short = {"a": "img_a", "b": "img_b", "o": "out_dir", "c": "config"}
            dests.add(short.get(tok[1:].split("=")[0], tok[1:]))
    return dests


def _load_config_into_args(args: argparse.Namespace) -> argparse.Namespace:
    """把 --config JSON 的键灌进 args,作为默认值;CLI 显式传参优先,'_' 开头键(注释)忽略。"""
    if not getattr(args, "config", None):
        return args
    import json
    cfg_path = Path(args.config).expanduser().resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"config 不存在: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    explicit = _explicit_cli_dests()
    path_keys = {"img_a", "img_b", "gt", "out_dir", "sam_ckpt"}
    applied = []
    for k, v in cfg.items():
        if k.startswith("_"):
            continue                       # 注释/元数据键
        if k in explicit:
            continue                       # CLI 显式传参优先
        if not hasattr(args, k):
            print(f"[config][WARN] 未知键忽略: {k}")
            continue
        if k in path_keys and isinstance(v, str):
            v = os.path.expanduser(os.path.expandvars(v))   # 展开 $SECOND / ~ 等
        setattr(args, k, v)
        applied.append(k)
    print(f"[config] 载入 {cfg_path.name}:{', '.join(applied)}")
    return args


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="TRACE dual-track:稀疏(XOR+CTR)×稠密(响应空间)双轨融合。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--config", "-c", type=str, default=None,
                   help="数据集/类别配置 JSON(如 OVCD/configs/whu.json);其中的超参作为默认值,"
                        "CLI 显式传参仍优先覆盖。prompt 等也可写在 config 里")
    p.add_argument("--img-a", "-a", type=str, default=None, help="前时相 T1:单图或目录(可写在 config)")
    p.add_argument("--img-b", "-b", type=str, default=None, help="后时相 T2:单图或目录(可写在 config)")
    p.add_argument("--prompt", type=str, default=None,
                   help="目标类别文本;'|' 分隔做响应场 ensemble(实例/CTR 用首短语)。"
                        "未给则必须由 --config 提供")
    p.add_argument("--direction", type=str, default="both", choices=["both", "appear", "disappear"])
    p.add_argument("--gt", type=str, default=None, help="变化 GT(可选,单对模式直接打 P/R/F1/IoU)")

    # dual track 融合方式 + 稀疏主轨(默认值 = sparse track 验证过的)
    p.add_argument("--fuse-mode", type=str, default="union",
                   choices=["union", "sparse"],
                   help="union=双轨并集;sparse=仅使用稀疏轨。")
    p.add_argument("--no-sparse", action="store_true", help="关稀疏轨(消融;== 纯 dense track)")
    p.add_argument("--no-ctr", action="store_true", help="稀疏轨跳过 CTR 阶段(消融)")
    p.add_argument("--feat-unchanged-thr", type=float, default=0.6,
                   help="XOR 连通域 vis_sim 均值 ≥ 此值整块剔除(sparse track 默认 0.6)")
    p.add_argument("--ctr-iou-thr", type=float, default=0.9,
                   help="CTR 召回 IoU ≥ 此值判伪变化(sparse track 默认 0.9)")
    p.add_argument("--ctr-max-blobs", type=int, default=64,
                   help="单方向最多 CTR 验证的候选数(面积 top-k;sparse track 默认 64)")
    p.add_argument("--iou-match-thr", type=float, default=0.3,
                   help="sparse track 阶段3:图斑级 IoU 匹配阈值(默认 0.3)")
    p.add_argument("--no-iou-align", action="store_true", help="关 sparse track 阶段3 IoU 残差兜底(消融)")
    # DataLoader 批量推理(批量目录模式;CPU worker 预取+归一化,backbone 按批前向)
    p.add_argument("--batch-size", type=int, default=4,
                   help="每批多少**对**(=2× 图/批过 backbone;默认 4=8 图/批;0=退回串行路径)")
    p.add_argument("--num-workers", type=int, default=4,
                   help="DataLoader CPU 预取进程数(默认 4)")

    # SAM3
    p.add_argument("--sam-ckpt", type=str,
                   default="./checkpoints/sam3.pt", help="Path to the local SAM3 checkpoint (.pt).")
    p.add_argument("--conf", type=float, default=0.35,
                   help="SAM3 instance confidence (default 0.35; dataset configs may set 0.15).")
    p.add_argument("--out-dir", "-o", type=str, default="./demo_trace_dual_out")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--gpu", type=int, default=None, metavar="ID")
    p.add_argument("--gpus", type=str, default=None,
                   help="多卡列表如 '0,1,2,3';批量目录模式自动 spawn worker(同 sparse track/response-space/dense track)")

    # 稠密轨决策(= dense track,原样)
    p.add_argument("--tau-region", type=float, default=0.12)
    p.add_argument("--min-area", type=int, default=64)
    p.add_argument("--no-dense-visual-support", action="store_true",
                   help="Ablation: replace response_gain*(1-vis_sim) by response_gain.")
    p.add_argument("--no-dense-score-gate", action="store_true",
                   help="Ablation: bypass the dense region score threshold.")
    p.add_argument("--veto-cover", type=float, default=0.6)
    p.add_argument("--ctr-box-dilation", type=float, default=1.2,
                   help="CTR bbox 膨胀系数(sparse track 默认 1.2)")

    feat_ms = p.add_mutually_exclusive_group()
    feat_ms.add_argument("--feat-multiscale", dest="feat_multiscale", action="store_true")
    feat_ms.add_argument("--no-feat-multiscale", dest="feat_multiscale", action="store_false")
    p.set_defaults(feat_multiscale=True)
    return p.parse_args()


def main() -> None:
    """多卡数据并行同 sparse track/response-space/dense track(复用 sparse_track._spawn_workers_and_wait;worker 跑 pairs[rk::ws])。"""
    args = parse_args()
    args = _load_config_into_args(args)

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
        sys.exit(sparse_track._spawn_workers_and_wait(gpu_ids, "[TRACE-Dual]"))
    if not is_worker and len(gpu_ids) > 1 and not batch_mode:
        print(f"[TRACE-Dual][WARN] 多卡但单对模式无法并行;只用 GPU {gpu_ids[0]}")
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids[0]

    if is_worker:
        rk = int(os.environ["_TRACE_RANK"])
        ws = int(os.environ["_TRACE_WORLD_SIZE"])
        if ws < 1 or rk < 0 or rk >= ws:
            raise ValueError(f"非法 worker rank/world_size: rk={rk} ws={ws}")
    else:
        rk, ws = 0, 1
    log = "[TRACE-Dual]" if ws == 1 else f"[TRACE-Dual][r{rk}/{ws}]"

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    prompts = dense_response._split_prompts(args.prompt)
    if not prompts:
        raise ValueError("--prompt 不能为空")

    sparse_tag = ("OFF(=纯dense track消融)" if args.no_sparse else
                  f"sparse track全三段[vis<{args.feat_unchanged_thr} → "
                  f"{'CTR_OFF' if args.no_ctr else f'CTR(iou≥{args.ctr_iou_thr},top{args.ctr_max_blobs})'} → "
                  f"{'IoU残差OFF' if args.no_iou_align else f'IoU残差(thr={args.iou_match_thr})'}]")
    print(f"{log} device={device} ckpt={args.sam_ckpt} conf={args.conf} CVD={cvd_raw!r}")
    print(f"{log} prompt={prompts} direction={args.direction} tau={args.tau_region} "
          f"fuse={args.fuse_mode}")
    print(f"{log} 稀疏主轨: {sparse_tag}")
    print(f"{log} 稠密轨: veto={args.veto_cover} visual_support="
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
        out = _forward_one_pair_dual_track(processor, pa, pb, args, prompts)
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

    # ---------- 批量(多卡:每 rank 跑 pairs_full[rk::ws]) ----------
    pairs_full = sparse_track._list_paired_image_paths(pa, pb)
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
    t0 = time.perf_counter()

    def _emit(name: str, out: dict) -> None:
        nonlocal n_ok, n_empty, n_sparse_px
        final01 = out["final01"]
        cv2.imwrite(str(out_dir / name), final01 * 255)
        n_ok += 1
        n_sparse_px += int(out["sparse01"].sum())
        if not np.any(final01):
            n_empty += 1

    if bs > 0:
        # DataLoader 路径:CPU worker 预取+归一化,2B 图一批过 backbone,逐对走状态版核心
        from . import batch_loader as obl
        from torch.utils.data import DataLoader
        ds = obl.PairDataset(pairs, processor.transform)
        dl = DataLoader(ds, batch_size=bs, num_workers=int(args.num_workers),
                        collate_fn=obl.collate_pairs, pin_memory=True, shuffle=False)
        pbar = (tqdm(total=len(pairs), desc=f"dual track r{rk}/{ws}" if ws > 1 else "dual track",
                     unit="pair", position=rk if ws > 1 else 0, leave=True,
                     dynamic_ncols=True) if tqdm is not None else None)
        for imgs, metas in dl:
            imgs = imgs.to(device, non_blocking=True)
            try:
                pair_states = obl.backbone_states_for_pairs(processor.model, imgs, metas)
            except Exception as err:
                n_fail += len(metas)
                m = f"[Error] 跳过整批({len(metas)}对): {type(err).__name__}: {err}"
                tqdm.write(m) if tqdm else print(m)
                if pbar:
                    pbar.update(len(metas))
                continue
            for (sa, sb), meta in zip(pair_states, metas):
                try:
                    out = _forward_states_dual_track(processor, sa, sb, args, prompts)
                    _emit(meta["name"], out)
                except Exception as err:
                    n_fail += 1
                    m = f"[Error] 跳过 {meta['name']}: {type(err).__name__}: {err}"
                    tqdm.write(m) if tqdm else print(m)
            if pbar:
                pbar.update(len(metas))
                pbar.set_postfix(ok=n_ok, fail=n_fail, empty=n_empty, refresh=True)
        if pbar:
            pbar.close()
    else:
        # 串行路径(--batch-size 0;回归对照用)
        if tqdm is not None and ws == 1:
            pbar = tqdm(pairs, desc="dual track", unit="pair", dynamic_ncols=True)
        elif tqdm is not None:
            pbar = tqdm(pairs, desc=f"dual track r{rk}/{ws}", unit="pair", position=rk, leave=True, dynamic_ncols=True)
        else:
            pbar = pairs
        for ipa, ipb in pbar:
            try:
                out = _forward_one_pair_dual_track(processor, ipa, ipb, args, prompts)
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
          f"用时 {time.perf_counter()-t0:.1f}s → {out_dir}")


if __name__ == "__main__":
    main()
