#!/usr/bin/env python3
"""Response-space change operations built on dense SAM3 concept responses."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# 复用 dense response（其顶层已 import sparse track，并在 import 时跑 sparse track 的 _apply_cuda_visible_from_argv 读取本进程
# --gpu/--gpus 设 CUDA_VISIBLE_DEVICES）。故第一件事就 import dense_response，GPU 可见性在 CUDA 初始化前设妥。

from . import dense_response  # noqa: E402

sparse_track = dense_response.sparse_track
torch = dense_response.torch
np = dense_response.np
cv2 = dense_response.cv2
F = dense_response.F
Image = dense_response.Image
tqdm = dense_response.tqdm
build_sam3_image_model = dense_response.build_sam3_image_model
Sam3Processor = dense_response.Sam3Processor


# ===================== 位置去偏（INSID3 ①，train-free） =====================


@torch.inference_mode()
def _estimate_positional_bases(
    processor: "Sam3Processor",
    size: int,
    rank: int,
    multiscale: bool,
    seed: int = 0,
) -> list["torch.Tensor | None"]:
    """用一张噪声图估计每层 backbone 特征的"位置子空间"正交基。

    INSID3：噪声图过 encoder 后，其特征几乎只剩与绝对坐标对齐的系统性激活。对各层特征
    ``F_noise ∈ (HW, C)`` 做 SVD，取前 ``rank`` 个右奇异向量当位置基 ``B ∈ (C, rank)``。
    基只在通道维 C 上定义，与空间分辨率无关，故估计一次即可跨所有图像对复用。

    返回与 ``_collect_vision_features`` 同序、同长的基列表（某层 SVD 失败则该层为 None）。
    """
    rng = np.random.default_rng(seed)
    noise = (rng.standard_normal((size, size, 3)) * 64.0 + 128.0).clip(0, 255).astype(np.uint8)
    state = processor.set_image(Image.fromarray(noise))
    feats = sparse_track._collect_vision_features(state, multiscale=multiscale)
    bases: list[torch.Tensor | None] = []
    for f in feats:
        c = int(f.shape[1])
        x = f[0].reshape(c, -1).transpose(0, 1).contiguous().to(torch.float32)  # (HW, C)
        r = min(int(rank), x.shape[0], x.shape[1])
        try:
            _, _, vh = torch.linalg.svd(x, full_matrices=False)  # vh: (k, C)
            bases.append(vh[:r].transpose(0, 1).contiguous())     # (C, r)
        except Exception:
            bases.append(None)
    return bases


def _debias_feature(f: "torch.Tensor", basis: "torch.Tensor | None") -> "torch.Tensor":
    """把特征 ``(1,C,H,W)`` 投影到位置基的正交补：``F̃ = F (I − B Bᵀ)``。basis 为 None 则原样返回。"""
    if basis is None:
        return f
    c = int(f.shape[1])
    h, w = int(f.shape[-2]), int(f.shape[-1])
    b = basis.to(f.device, f.dtype)
    x = f[0].reshape(c, -1).transpose(0, 1)          # (HW, C)
    x = x - (x @ b) @ b.transpose(0, 1)              # 去掉位置分量
    return x.transpose(0, 1).contiguous().reshape(1, c, h, w)


@torch.inference_mode()
def _build_vissim_debiased(
    state_a: dict,
    state_b: dict,
    out_hw: tuple[int, int],
    multiscale: bool,
    bases: "list | None",
) -> np.ndarray:
    """去偏版 vis_sim：逐层先位置去偏，再算 T1↔T2 cosine，上采到原图求平均（A 信号，门控用）。

    与 sparse track ``_build_unchanged_conf`` 唯一差异是 cosine 之前插了 ``_debias_feature``；bases=None
    时与 sparse track 行为一致。
    """
    h, w = out_hw
    fa = sparse_track._collect_vision_features(state_a, multiscale=multiscale)
    fb = sparse_track._collect_vision_features(state_b, multiscale=multiscale)
    if len(fa) != len(fb):
        fa, fb = fa[-1:], fb[-1:]
    bs = bases if (bases is not None and len(bases) == len(fa)) else [None] * len(fa)

    sim_sum: torch.Tensor | None = None
    n_layers = 0
    for fa_i, fb_i, b_i in zip(fa, fb, bs):
        if fa_i.shape[1] != fb_i.shape[1]:
            continue
        if fa_i.shape[-2:] != fb_i.shape[-2:]:
            fb_i = F.interpolate(fb_i, size=fa_i.shape[-2:], mode="bilinear", align_corners=False)
        fa_d = _debias_feature(fa_i, b_i)
        fb_d = _debias_feature(fb_i, b_i)
        cos_l = (sparse_track._l2_normalize(fa_d, 1) * sparse_track._l2_normalize(fb_d, 1)).sum(1).clamp(-1.0, 1.0).clamp_min(0.0)
        cos_full = F.interpolate(
            cos_l.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False
        ).squeeze(1).squeeze(0)
        sim_sum = cos_full if sim_sum is None else sim_sum + cos_full
        n_layers += 1

    if sim_sum is None or n_layers == 0:
        raise RuntimeError("两期之间没有可比较的视觉特征层。")
    return (sim_sum / float(n_layers)).clamp(0.0, 1.0).cpu().numpy().astype(np.float32)


# ===================== 跨期响应标定 + 实例候选 =====================


def _calibrate(field: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    """逐图分位归一化到 [0,1]，抵消两期前向的 score 尺度漂移；近乎全零的场返回全零。"""
    f = field.astype(np.float32)
    a = float(np.percentile(f, lo))
    b = float(np.percentile(f, hi))
    if b - a < 1e-6:
        return np.zeros_like(f)
    return np.clip((f - a) / (b - a), 0.0, 1.0)


@torch.inference_mode()
def _sam3_instances(
    processor: "Sam3Processor",
    pil: "Image.Image",
    prompt: str,
    only_best: bool,
) -> tuple[np.ndarray, list[np.ndarray], dict]:
    """跑一次 SAM3 文本分割，返回 (并集掩膜, 实例掩膜列表[bool], state)。实例即 INSID3 的候选区域。"""
    union, _, state = sparse_track._sam3_run(processor, pil, prompt, only_best)
    masks = state.get("masks")
    inst: list[np.ndarray] = []
    if masks is not None:
        n = int(masks.shape[0]) if torch.is_tensor(masks) else len(masks)
        for i in range(n):
            inst.append(sparse_track._to_numpy_mask(masks, i).astype(bool))
    return union.astype(np.uint8), inst, state


# ===================== INSID3 区域原型决策 =====================


def _region_refine(
    inst_a: list[np.ndarray],
    inst_b: list[np.ndarray],
    r1: np.ndarray,
    r2: np.ndarray,
    vis_sim: np.ndarray,
    *,
    direction: str,
    tau: float,
    min_area: int,
    combine: str = "mul",
    alpha: float = 0.6,
) -> tuple[np.ndarray, np.ndarray]:
    """区域级变化决策（INSID3 区域原型 + 同模态门控）。

    对每个候选区域 G（SAM3 实例掩膜）算区域原型分，两种组合方式：
      - ``mul``（默认，保守 AND）：``mean_G(ReLU(Δr)) · mean_G(1 − vis_sim)``。两项都得高才留，
        precision 高但 recall 偏低；tau 取小（~0.08~0.15）。
      - ``sum``（提 recall）：``α·mean_G(ReLU(Δr)) + (1−α)·mean_G(1 − vis_sim)``。任一项强即可
        部分顶上,召回更高;因是均值量级,tau 需取大(~0.4~0.6)。
    appeared 用 ``r2−r1`` 且候选取 T2 实例；disappeared 用 ``r1−r2`` 且候选取 T1 实例。
    ``score ≥ tau`` 的整块判为变化。区域原型（均值）压逐像素噪声、抗亚像素配准误差。

    Returns: (final01, score_pixel)  —— score_pixel 仅供诊断/可视化落盘（与决策同组合方式）。
    """
    H, W = r1.shape
    gain = np.clip(r2 - r1, 0.0, 1.0)   # appeared
    loss = np.clip(r1 - r2, 0.0, 1.0)   # disappeared
    app = np.clip(1.0 - vis_sim, 0.0, 1.0)

    def _score(ds: float, ap: float) -> float:
        if combine == "sum":
            return alpha * ds + (1.0 - alpha) * ap
        return ds * ap

    def keep(comp: np.ndarray, signal: np.ndarray) -> bool:
        if int(comp.sum()) < min_area:
            return False
        return _score(float(signal[comp].mean()), float(app[comp].mean())) >= tau

    out = np.zeros((H, W), dtype=np.uint8)
    if direction in ("both", "appear"):
        for comp in inst_b:
            if keep(comp, gain):
                out[comp] = 1
    if direction in ("both", "disappear"):
        for comp in inst_a:
            if keep(comp, loss):
                out[comp] = 1

    if direction == "appear":
        resp = gain
    elif direction == "disappear":
        resp = loss
    else:
        resp = np.maximum(gain, loss)
    if combine == "sum":
        score_pixel = (alpha * resp + (1.0 - alpha) * app).astype(np.float32)
    else:
        score_pixel = (resp * app).astype(np.float32)
    return out, score_pixel


# ===================== 单对处理 =====================


@torch.inference_mode()
def _forward_one_pair_v9(
    processor: "Sam3Processor",
    path_a: Path,
    path_b: Path,
    args: argparse.Namespace,
    prompts: list[str],
    bases: "list | None",
) -> dict[str, object]:
    """单对前向：实例候选 → 去偏 vis_sim → 响应场做差(标定) → 区域原型决策 → [精修]。"""
    pil_a, pil_b, h0, w0 = dense_response._load_pair_pils(path_a, path_b)
    inst_prompt = prompts[0] if prompts else ""

    # SAM3 文本分割（候选区域）；state 缓存 backbone 视觉特征供 vis_sim / 响应场复用
    _, inst_a, state_a = _sam3_instances(processor, pil_a, inst_prompt, bool(args.only_best))
    _, inst_b, state_b = _sam3_instances(processor, pil_b, inst_prompt, bool(args.only_best))

    # A：vis_sim（vision_features 在 set_text_prompt 后仍保留，可在此安全计算）。位置去偏默认关
    # （WHU 实测 SAM3 Hiera 无 DINOv3 式位置偏置，去偏反削有效信号），仅 --debias 时启用。
    vis_sim = _build_vissim_debiased(
        state_a, state_b, (h0, w0), bool(args.feat_multiscale),
        bases if args.debias else None,
    )

    # B：文本概念响应场（grounding 软响应，主信号）。逐图分位标定默认关（WHU 实测标定拉伸 T1
    # 噪声、压住真新增 → 掉 recall），仅 --calibrate 时启用。
    agg = str(args.field_agg)
    r1 = dense_response._dense_semantic_field(processor, state_a, prompts, agg)
    r2 = dense_response._dense_semantic_field(processor, state_b, prompts, agg)
    if args.calibrate:
        r1 = _calibrate(r1)
        r2 = _calibrate(r2)

    final01, score_pixel = _region_refine(
        inst_a, inst_b, r1, r2, vis_sim,
        direction=str(args.direction),
        tau=float(args.tau_region),
        min_area=int(args.min_area),
        combine=str(args.combine),
        alpha=float(args.alpha),
    )
    final01 = dense_response._filter_min_area(final01, int(args.min_area))

    if args.refine and np.any(final01):
        final01 = dense_response._refine_with_sam3(
            processor=processor,
            pil_b=pil_b,
            coarse01=final01,
            prompt_b=inst_prompt,
            box_dilation=float(args.ctr_box_dilation),
            min_area=int(args.min_area),
            keep_iou=float(args.refine_iou),
        )

    return {
        "h0": h0, "w0": w0, "pil_a": pil_a, "pil_b": pil_b,
        "r1": r1, "r2": r2, "vis_sim": vis_sim, "score": score_pixel,
        "n_inst_a": len(inst_a), "n_inst_b": len(inst_b),
        "final01": final01.astype(np.uint8),
    }


# ===================== CLI =====================


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="TRACE response-space：响应空间单文本开放词汇变化检测（响应做差 + 位置去偏 + INSID3 区域原型）。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--img-a", "-a", type=str, required=True, help="前时相 T1：单图或目录")
    p.add_argument("--img-b", "-b", type=str, required=True, help="后时相 T2：单图或目录")
    p.add_argument(
        "--prompt", type=str, required=True,
        help="目标类别文本（如 building）；支持 '|' 分隔做响应场 ensemble（实例分割用首个短语）",
    )
    p.add_argument(
        "--direction", type=str, default="both", choices=["both", "appear", "disappear"],
        help="检测方向：both=新增∪消失（默认）；appear=仅新增；disappear=仅消失",
    )
    p.add_argument("--field-agg", type=str, default="max", choices=["max", "mean"],
                   help="ensemble 多短语响应场合并方式（默认 max）")

    # SAM3
    p.add_argument("--sam-ckpt", type=str,
                   default="./checkpoints/sam3.pt", help="Path to the local SAM3 checkpoint (.pt).")
    p.add_argument("--conf", type=float, default=0.35,
                   help="SAM3 instance confidence (default 0.35; dataset configs may set 0.15).")
    p.add_argument("--only-best", action="store_true", help="每期只保留分数最高实例作为候选")
    p.add_argument("--out-dir", "-o", type=str, default="./demo_v9_out")
    p.add_argument("--device", type=str, default=None, help="cuda | cpu；默认自动")
    p.add_argument("--gpu", type=int, default=None, metavar="ID",
                   help="单卡指定（等价 CUDA_VISIBLE_DEVICES=ID，import 时即生效）")
    p.add_argument("--gpus", type=str, default=None,
                   help="多卡列表如 '0,1,2,3'（等价 CUDA_VISIBLE_DEVICES=...）；"
                        "批量目录模式会自动按卡数 spawn worker 数据并行（同 sparse track）")

    # 决策
    p.add_argument("--tau-region", type=float, default=0.15,
                   help="区域原型分阈值（默认 0.15，= WHU 已知最优 #3 的取值）。mul 组合下 ~0.08~0.15；"
                        "sum 组合下因量级偏大需取 ~0.4~0.6。降低提 recall、升高提 precision")
    p.add_argument("--min-area", type=int, default=64, help="变化连通域最小面积（像素）")
    p.add_argument("--combine", type=str, default="mul", choices=["mul", "sum"],
                   help="区域分组合：mul=mean(ReLU(Δr))·mean(1-vis_sim)（保守 AND，默认）；"
                        "sum=α·mean(ReLU(Δr))+(1-α)·mean(1-vis_sim)（提 recall）")
    p.add_argument("--alpha", type=float, default=0.6,
                   help="combine=sum 时响应差项权重 α（默认 0.6）；mul 时忽略")

    # 位置去偏（INSID3 ①）：WHU 实测 SAM3 无 DINOv3 式位置偏置、去偏帮倒忙，故默认关，仅 --debias 开
    p.add_argument("--debias", action="store_true",
                   help="开启位置去偏（默认关；仅对有位置偏置的 backbone 有益，SAM3 Hiera 实测无益）")
    p.add_argument("--debias-rank", type=int, default=8, help="位置子空间维度 s（前 s 个右奇异向量）")
    p.add_argument("--debias-noise-size", type=int, default=1024, help="估计位置基的噪声图边长")

    # 标定：WHU 实测逐图分位标定拉伸 T1 噪声、压住真新增 → 掉 recall，故默认关，仅 --calibrate 开
    p.add_argument("--calibrate", action="store_true",
                   help="开启响应场逐图分位标定（默认关；两期同模型同 prompt 时通常不需要）")

    # 多尺度特征（与 sparse track/dense response 一致）
    feat_ms = p.add_mutually_exclusive_group()
    feat_ms.add_argument("--feat-multiscale", dest="feat_multiscale", action="store_true")
    feat_ms.add_argument("--no-feat-multiscale", dest="feat_multiscale", action="store_false")
    p.set_defaults(feat_multiscale=True)

    # 可选边界精修（复用 dense response 的 SAM3 text+box 精修）
    p.add_argument("--refine", action="store_true", help="开启 SAM3 text+box 边界精修（默认关）")
    p.add_argument("--refine-iou", type=float, default=0.3, help="精修：召回 mask 与粗块 IoU≥此值才替换")
    p.add_argument("--ctr-box-dilation", type=float, default=1.2, help="精修 box 膨胀倍数")

    return p.parse_args()


def main() -> None:
    """入口。多卡数据并行沿用 sparse track 机制（复用 ``sparse_track._spawn_workers_and_wait``）：
    父进程检测 ``CUDA_VISIBLE_DEVICES`` 卡数 N，批量目录模式下 N>1 时自动 spawn N 个 worker
    （每 worker 独占 1 卡、各跑 ``pairs[rank::N]``）并阻塞等齐；单对图或 N=1 退化为单进程。
    worker 经环境变量 ``_TRACE_RANK`` / ``_TRACE_WORLD_SIZE`` 协调切片（与 sparse track/sparse track 同名，
    故 import 时 sparse_track 的 ``_apply_cuda_visible_from_argv`` 会对 worker 跳过 argv 重解析）。
    """
    args = parse_args()

    # ----- 角色判定：父进程 vs worker 子进程 -----
    is_worker = "_TRACE_RANK" in os.environ
    # 仅父进程允许用 --gpu/--gpus 覆写 CVD；worker 已被父进程显式分到单卡，覆写会让它重看全部卡。
    if not is_worker:
        if args.gpus is not None and str(args.gpus).strip() != "":
            os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpus).strip()
        elif args.gpu is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(int(args.gpu))
    cvd_raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpu_ids = [g.strip() for g in cvd_raw.split(",") if g.strip()]

    # 提前判定 batch_mode（spawn 决策需要）：父进程在 spawn 前不构造 SAM3、不占任何 CUDA 资源
    pa = Path(args.img_a).expanduser().resolve()
    pb = Path(args.img_b).expanduser().resolve()
    if not pa.exists() or not pb.exists():
        raise FileNotFoundError(f"路径不存在: {pa} 或 {pb}")
    if pa.is_dir() != pb.is_dir():
        raise ValueError("-a 与 -b 必须同为目录或同为图像文件。")
    batch_mode = pa.is_dir()

    # 父进程 + 批量 + 多卡 → spawn N 个 worker（每卡 1 个）阻塞等齐后退出（复用 sparse track/sparse track spawn）
    if not is_worker and len(gpu_ids) > 1 and batch_mode:
        sys.exit(sparse_track._spawn_workers_and_wait(gpu_ids, "[TRACE-Response]"))
    # 父进程 + 单对 + 多卡 → 单对无法并行，只用第一张卡
    if not is_worker and len(gpu_ids) > 1 and not batch_mode:
        print(f"[TRACE-Response][WARN] CUDA_VISIBLE_DEVICES={cvd_raw} 含 {len(gpu_ids)} 张卡，"
              f"但单对模式无法并行；只用 GPU {gpu_ids[0]}")
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids[0]

    # 此时要么单进程父进程（≤1 卡），要么 worker 子进程
    if is_worker:
        rk = int(os.environ["_TRACE_RANK"])
        ws = int(os.environ["_TRACE_WORLD_SIZE"])
        if ws < 1 or rk < 0 or rk >= ws:
            raise ValueError(f"非法 worker rank/world_size: rk={rk} ws={ws}")
    else:
        rk, ws = 0, 1
    log_prefix = "[TRACE-Response]" if ws == 1 else f"[TRACE-Response][r{rk}/{ws}]"

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    prompts = dense_response._split_prompts(args.prompt)
    if not prompts:
        raise ValueError("--prompt 不能为空")

    print(f"{log_prefix} device={device}  ckpt={args.sam_ckpt}  conf={args.conf}  "
          f"CVD={os.environ.get('CUDA_VISIBLE_DEVICES', '')!r}")
    print(f"{log_prefix} prompt={prompts}  direction={args.direction}  agg={args.field_agg}")
    _comb = f"sum(α={args.alpha})" if args.combine == "sum" else "mul"
    print(f"{log_prefix} tau_region={args.tau_region}  combine={_comb}  min_area={args.min_area}  "
          f"debias={f'rank={args.debias_rank}' if args.debias else 'OFF'}  "
          f"calibrate={'ON' if args.calibrate else 'OFF'}  refine={'ON' if args.refine else 'OFF'}")

    model = build_sam3_image_model(
        bpe_path=None, device=device, eval_mode=True, checkpoint_path=args.sam_ckpt,
        load_from_HF=False, enable_segmentation=True, enable_inst_interactivity=False,
        compile=False,
    )
    processor = Sam3Processor(model, device=device, confidence_threshold=args.conf)

    # 位置基：用噪声图估计一次，跨所有对复用（基在通道维定义，与分辨率无关）。默认关，仅 --debias 开
    bases = None
    if args.debias:
        bases = _estimate_positional_bases(
            processor, int(args.debias_noise_size), int(args.debias_rank),
            bool(args.feat_multiscale),
        )

    # ---------- 单对 ----------
    if not batch_mode:
        out = _forward_one_pair_v9(processor, pa, pb, args, prompts, bases)
        final01 = out["final01"]
        dense_response._save_gray(out_dir / f"{pa.stem}_r1.png", out["r1"])
        dense_response._save_gray(out_dir / f"{pa.stem}_r2.png", out["r2"])
        dense_response._save_gray(out_dir / f"{pa.stem}_vis_sim.png", out["vis_sim"])
        dense_response._save_gray(out_dir / f"{pa.stem}_score.png", out["score"])
        cv2.imwrite(str(out_dir / f"{pa.stem}_final.png"), final01 * 255)
        _st = lambda a: f"max={float(a.max()):.3f} mean={float(a.mean()):.4f}"
        print(f"[TRACE-Response][diag] inst_a={out['n_inst_a']} inst_b={out['n_inst_b']} | "
              f"r1 {_st(out['r1'])} | r2 {_st(out['r2'])} | vis_sim {_st(out['vis_sim'])}")
        print(f"[TRACE-Response][diag] score {_st(out['score'])} (tau={args.tau_region}) "
              f"change_ratio={float(final01.mean()):.4f} → {out_dir}")
        return

    # ---------- 批量（多卡：每 rank 只跑 pairs_full[rk::ws]，stride 切让负载更均匀）----------
    pairs_full = sparse_track._list_paired_image_paths(pa, pb)
    pairs = pairs_full[rk::ws] if ws > 1 else pairs_full
    if ws > 1:
        print(f"{log_prefix} 批量: 全量 {len(pairs_full)} 对 → 本 rank {len(pairs)} 对 "
              f"(stride={ws}, offset={rk}) → {out_dir}")
    else:
        print(f"{log_prefix} 批量: {len(pairs)} 对；仅写与 -a 同名 final 掩膜 → {out_dir}")
    n_ok = n_fail = n_empty = 0
    t0 = time.perf_counter()
    if tqdm is not None and ws == 1:
        pbar = tqdm(pairs, desc="response-space", unit="pair", dynamic_ncols=True)
    elif tqdm is not None:
        pbar = tqdm(pairs, desc=f"response-space r{rk}/{ws}", unit="pair", position=rk, leave=True, dynamic_ncols=True)
    else:
        pbar = pairs
    for ipa, ipb in pbar:
        try:
            out = _forward_one_pair_v9(processor, ipa, ipb, args, prompts, bases)
            final01 = out["final01"]
        except Exception as err:
            n_fail += 1
            msg = f"[Error] 跳过 {ipa.name}: {err}"
            tqdm.write(msg) if tqdm else print(msg)
            continue
        cv2.imwrite(str(out_dir / ipa.name), final01 * 255)
        n_ok += 1
        if not np.any(final01):
            n_empty += 1
        if tqdm:
            pbar.set_postfix(ok=n_ok, fail=n_fail, empty=n_empty, refresh=True)
    print(f"{log_prefix} 批量完成: 本 rank ok={n_ok} fail={n_fail} empty={n_empty} "
          f"(全量 {len(pairs_full)}) 用时 {time.perf_counter()-t0:.1f}s → {out_dir}")
    if n_ok and n_empty == n_ok:
        print(f"{log_prefix}[WARN] 本 rank 全空掩膜。多半是 --prompt 响应太弱或 --tau-region 过高；"
              "先用单对模式看 [diag] 的 r1/r2/score 量级再定位。")


if __name__ == "__main__":
    main()
