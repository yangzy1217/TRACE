#!/usr/bin/env python3
"""Dense concept-response extraction and transition-style response maps."""
from __future__ import annotations

import os
import argparse
import sys
import time
from pathlib import Path

# 复用 sparse track：import 时会跑 sparse track 模块顶层的 _apply_cuda_visible_from_argv()（读本进程 argv 的
# --gpu/--gpus 并设 CUDA_VISIBLE_DEVICES），随后 sparse track 才 import torch —— 因此只要本文件第一件
# 事就 import sparse_track，GPU 可见性即在 CUDA 初始化前设妥。

from . import sparse_track  # noqa: E402

# 继承 sparse track 已 import 好的库与 SAM3 构造器，避免重复 import / 版本漂移
torch = sparse_track.torch
np = sparse_track.np
cv2 = sparse_track.cv2
F = sparse_track.F
Image = sparse_track.Image
tqdm = sparse_track.tqdm
build_sam3_image_model = sparse_track.build_sam3_image_model
Sam3Processor = sparse_track.Sam3Processor


# ----------------------- prompt ensemble -----------------------


def _split_prompts(s: str | None) -> list[str]:
    """``"a|b|c"`` → ``["a","b","c"]``；去空白、去空项。单短语时返回单元素列表。"""
    if not s:
        return []
    return [p.strip() for p in str(s).split("|") if p.strip()]


# ----------------------- 稠密语义场（沿用 SAM3 检测头） -----------------------


@torch.inference_mode()
def _dense_semantic_field(
    processor: "Sam3Processor",
    state: dict,
    prompts: list[str],
    agg: str = "max",
) -> np.ndarray:
    """对单期影像，用 SAM3 grounding head 产出某概念的**稠密软概率场** ``(H,W) ∈ [0,1]``。

    与 ``Sam3Processor._forward_grounding`` 的关键差异：**不做 confidence 阈值化**，保留全部
    query 的软 mask，按 ``prob_q = sigmoid(pred_logits) · sigmoid(presence)`` 加权后对 query
    取 max → 得到"该类在每个像素的存在强度"。这正是跨模态 text→区域 信号的 train-free 取法
    （图文对齐发生在 grounding head 内部，故必须过这颗头，而非对 backbone 特征直接 cosine）。

    ensemble：对 ``prompts`` 内每个短语各跑一次（backbone 已缓存，仅 text 前向 + head 前向），
    再按 ``agg`` 合并（``max`` 默认 / ``mean``）。
    """
    if not prompts:
        h = int(state["original_height"])
        w = int(state["original_width"])
        return np.zeros((h, w), dtype=np.float32)

    model = processor.model
    H = int(state["original_height"])
    W = int(state["original_width"])
    acc: np.ndarray | None = None

    for prompt in prompts:
        # 复刻 set_text_prompt 的前半段：注入文本特征 + dummy 几何 prompt，但随后直接调
        # forward_grounding 取**原始** outputs（不经 processor 的 keep 阈值过滤）。
        text_outputs = model.backbone.forward_text([prompt], device=processor.device)
        state["backbone_out"].update(text_outputs)
        state["geometric_prompt"] = model._get_dummy_prompt()
        out = model.forward_grounding(
            backbone_out=state["backbone_out"],
            find_input=processor.find_stage,
            geometric_prompt=state["geometric_prompt"],
            find_target=None,
        )

        logits = out["pred_logits"]                # 期望 [B, Q, 1]
        masks = out["pred_masks"]                  # 期望 [B, Q, h, w]
        if masks.dim() == 3:                       # 容错：[Q,h,w] → [1,Q,h,w]
            masks = masks.unsqueeze(0)
        if logits.dim() == 3:
            probs = logits.sigmoid().squeeze(-1)   # [B,Q]
        else:
            probs = logits.sigmoid()               # [B,Q]
        pres = out.get("presence_logit_dec", None)
        if pres is not None:
            pres = pres.sigmoid()
            if pres.dim() == 3:
                pres = pres.squeeze(-1)            # [B,1]
            probs = probs * pres                   # [B,Q] * [B,1] → [B,Q]
        if probs.dim() == 1:
            probs = probs.unsqueeze(0)             # 容错对齐 B 维

        m = masks.sigmoid().to(torch.float32)
        m_up = F.interpolate(m, size=(H, W), mode="bilinear", align_corners=False)  # [B,Q,H,W]
        w_q = probs[..., None, None].to(torch.float32)                              # [B,Q,1,1]
        field_t = (m_up * w_q).amax(dim=1)[0].clamp(0.0, 1.0)                       # [H,W]
        field = field_t.detach().cpu().numpy().astype(np.float32)

        if acc is None:
            acc = field
        elif agg == "mean":
            acc = acc + field
        else:  # max
            acc = np.maximum(acc, field)

    if acc is None:
        return np.zeros((H, W), dtype=np.float32)
    if agg == "mean" and len(prompts) > 1:
        acc = acc / float(len(prompts))
    return acc.astype(np.float32)


def _filter_min_area(mask01: np.ndarray, min_area: int) -> np.ndarray:
    """8 连通域分解，丢弃面积 < ``min_area`` 的碎块。"""
    x = (mask01 > 0).astype(np.uint8)
    if min_area <= 0 or not np.any(x):
        return x
    num, labels = cv2.connectedComponents(x)
    keep = np.zeros_like(x, dtype=np.uint8)
    for i in range(1, num):
        comp = labels == i
        if int(comp.sum()) >= min_area:
            keep[comp] = 1
    return keep


# ----------------------- 可选：SAM3 box-prompt 边界精修 -----------------------


@torch.inference_mode()
def _refine_with_sam3(
    processor: "Sam3Processor",
    pil_b: "Image.Image",
    coarse01: np.ndarray,
    prompt_b: str,
    box_dilation: float,
    min_area: int,
    keep_iou: float,
) -> np.ndarray:
    """对粗变化块逐个用 text+box 调一次 SAM3，贴合边界（再次沿用检测头）。

    每块：bbox→归一化→``add_geometric_prompt(box, True)``（复用 ``set_text_prompt`` 缓存的
    类别文本，走 text+box 联合 prompt）。若召回 mask 与原块 IoU ≥ ``keep_iou`` 则用 SAM3 mask
    替换（更贴边）；否则回退保留粗块（守卫，防止 stuff 类过/欠分割把结果带偏）。
    """
    H, W = coarse01.shape
    refined = np.zeros((H, W), dtype=np.uint8)
    blobs = sparse_track._extract_blobs_with_bbox(coarse01, min_area=min_area, max_blobs=None)
    if not blobs:
        return refined

    state = processor.set_image(pil_b)
    processor.set_text_prompt(prompt_b, state)  # 缓存类别文本特征

    for comp, bbox in blobs:
        comp_b = comp.astype(bool)
        box_norm = sparse_track._bbox_to_cxcywh_norm(bbox, H, W, box_dilation)
        try:
            sparse_track._reset_geom_keep_text(state)
            state = processor.add_geometric_prompt(box_norm, True, state)
        except Exception:
            refined[comp_b] = 1
            continue
        masks = state.get("masks")
        got = np.zeros((H, W), dtype=bool)
        if masks is not None:
            n = int(masks.shape[0]) if torch.is_tensor(masks) else len(masks)
            for i in range(n):
                got |= sparse_track._to_numpy_mask(masks, i).astype(bool)
        if got.any():
            inter = int(np.logical_and(got, comp_b).sum())
            union = int(np.logical_or(got, comp_b).sum())
            iou = (inter / union) if union > 0 else 0.0
            if iou >= keep_iou:
                refined[got] = 1
                continue
        refined[comp_b] = 1  # 回退保留粗块
    return refined


# ----------------------- 单对处理（transition 模式） -----------------------


def _load_pair_pils(path_a: Path, path_b: Path) -> tuple["Image.Image", "Image.Image", int, int]:
    """读 T1/T2 → 必要时把 T2 resize 到 T1 → 返回 (pil_a, pil_b, H, W)。"""
    pil_a = Image.open(path_a).convert("RGB")
    pil_b = Image.open(path_b).convert("RGB")
    if pil_a.size != pil_b.size:
        pil_b = pil_b.resize(pil_a.size, Image.Resampling.BILINEAR)
    return pil_a.copy(), pil_b.copy(), pil_a.size[1], pil_a.size[0]


@torch.inference_mode()
def _forward_one_pair_transition(
    processor: "Sam3Processor",
    path_a: Path,
    path_b: Path,
    args: argparse.Namespace,
    prompts_a: list[str],
    prompts_b: list[str],
) -> dict[str, object]:
    """单对图像的 transition 前向：vis_sim + 4 稠密场 → 特征级融合 → 阈值/形态学 → [精修]。"""
    pil_a, pil_b, h0, w0 = _load_pair_pils(path_a, path_b)

    # set_image 各一次（视觉 backbone 特征缓存进 state；下面所有 text 前向都复用它）
    state_a = processor.set_image(pil_a)
    state_b = processor.set_image(pil_b)

    # vis_sim 先算：此刻 backbone_out 还是纯视觉特征（尚未注入任何 language_features）
    _, vis_sim = sparse_track._build_unchanged_conf(
        state_a=state_a,
        state_b=state_b,
        out_hw=(h0, w0),
        multiscale=bool(args.feat_multiscale),
    )

    agg = str(args.field_agg)
    P_A1 = _dense_semantic_field(processor, state_a, prompts_a, agg)  # T1 像 A
    P_B1 = _dense_semantic_field(processor, state_a, prompts_b, agg)  # T1 像 B
    P_A2 = _dense_semantic_field(processor, state_b, prompts_a, agg)  # T2 像 A
    P_B2 = _dense_semantic_field(processor, state_b, prompts_b, agg)  # T2 像 B

    # 特征级融合：P_A1·P_B2 是"曾是A今为B"；ReLU 差项抑制静态区；1-vis_sim 剔除伪转移
    score = (P_A1 * P_B2).astype(np.float32)
    if args.trans_suppress_static:
        score = score * np.clip(P_B2 - P_B1, 0.0, 1.0) * np.clip(P_A1 - P_A2, 0.0, 1.0)
    if args.trans_use_vissim:
        score = score * np.clip(1.0 - vis_sim, 0.0, 1.0)

    raw01 = (score >= float(args.trans_thr)).astype(np.uint8)
    if int(args.trans_open_ksize) > 0:
        k = np.ones((int(args.trans_open_ksize), int(args.trans_open_ksize)), np.uint8)
        raw01 = cv2.morphologyEx(raw01, cv2.MORPH_OPEN, k)
    final01 = _filter_min_area(raw01, int(args.trans_min_area))

    if args.trans_refine and np.any(final01):
        final01 = _refine_with_sam3(
            processor=processor,
            pil_b=pil_b,
            coarse01=final01,
            prompt_b=prompts_b[0] if prompts_b else "",
            box_dilation=float(args.ctr_box_dilation),
            min_area=int(args.trans_min_area),
            keep_iou=float(args.trans_refine_iou),
        )

    return {
        "h0": h0, "w0": w0,
        "pil_a": pil_a, "pil_b": pil_b,
        "P_A1": P_A1, "P_A2": P_A2, "P_B1": P_B1, "P_B2": P_B2,
        "vis_sim": vis_sim, "score": score,
        "final01": final01,
    }


# ----------------------- CLI -----------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="TRACE dense-response: From-A-to-B 语义转移（transition）+ 保留 sparse track 单类二值（binary）。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # ----- 路径 / 模式 / prompt -----
    p.add_argument("--img-a", "-a", type=str, required=True, help="前时相 T1：单图或目录")
    p.add_argument("--img-b", "-b", type=str, required=True, help="后时相 T2：单图或目录")
    p.add_argument(
        "--mode", type=str, default="transition", choices=["transition", "binary"],
        help="transition=From-A-to-B 语义转移（默认）；binary=回退 sparse track 单类二值管线",
    )
    p.add_argument(
        "--prompt-a", type=str, default=None,
        help="A 类文本（transition 的'从'类，如 grassland）；支持 '|' 分隔做 ensemble。"
             "binary 模式下为 T1 文本，省略则同 --prompt-b（原样整串交给 sparse track，不拆 ensemble）",
    )
    p.add_argument(
        "--prompt-b", type=str, required=True,
        help="B 类文本（transition 的'到'类，如 playground）；支持 '|' 分隔做 ensemble",
    )
    p.add_argument(
        "--field-agg", type=str, default="max", choices=["max", "mean"],
        help="ensemble 多短语稠密场的合并方式（默认 max）",
    )

    # ----- SAM3 -----
    p.add_argument(
        "--sam-ckpt", type=str,
        default="./checkpoints/sam3.pt", help="Path to the local SAM3 checkpoint (.pt).",
    )
    p.add_argument("--conf", type=float, default=0.35,
                   help="SAM3 instance confidence (default 0.35; dataset configs may set 0.15).")
    p.add_argument("--only-best", action="store_true", help="[binary] 每期只保留分数最高实例")
    p.add_argument("--out-dir", "-o", type=str, default="./demo_v8_out")
    p.add_argument("--device", type=str, default=None, help="cuda | cpu；默认自动")
    p.add_argument("--gpu", type=int, default=None, metavar="ID", help="单卡指定（import 时即生效）")
    p.add_argument(
        "--gpus", type=str, default=None,
        help="多卡列表（等价于 CUDA_VISIBLE_DEVICES=...），如 '0,1,2'；批量模式会自动按卡数 spawn worker",
    )

    # ----- transition 专属 -----
    p.add_argument(
        "--trans-thr", type=float, default=0.10,
        help="融合分数二值化阈值（默认 0.10；四项相乘后量级偏小，需按数据集调）",
    )
    p.add_argument(
        "--no-trans-suppress-static", dest="trans_suppress_static", action="store_false",
        help="关掉 ReLU(P_B2-P_B1)·ReLU(P_A1-P_A2) 静态抑制项（消融用）",
    )
    p.add_argument(
        "--no-trans-vissim", dest="trans_use_vissim", action="store_false",
        help="关掉 (1-vis_sim) 外观变化门（消融用）",
    )
    p.set_defaults(trans_suppress_static=True, trans_use_vissim=True)
    p.add_argument("--trans-open-ksize", type=int, default=3, help="形态学开运算核大小（0=不做）")
    p.add_argument("--trans-min-area", type=int, default=64, help="变化连通域最小面积（像素）")
    p.add_argument("--trans-refine", action="store_true", help="开启 SAM3 text+box 边界精修（默认关）")
    p.add_argument("--trans-refine-iou", type=float, default=0.3, help="精修：召回 mask 与粗块 IoU≥此值才替换")

    # ----- binary 模式透传给 sparse track._forward_one_pair 的参数（默认与 sparse track 一致）-----
    p.add_argument("--feat-unchanged-thr", type=float, default=0.6)
    feat_ms = p.add_mutually_exclusive_group()
    feat_ms.add_argument("--feat-multiscale", dest="feat_multiscale", action="store_true")
    feat_ms.add_argument("--no-feat-multiscale", dest="feat_multiscale", action="store_false")
    p.set_defaults(feat_multiscale=True)
    p.add_argument("--no-ctr", action="store_true")
    p.add_argument("--ctr-mode", type=str, default="text+box", choices=["text+box", "box"])
    p.add_argument("--ctr-iou-thr", type=float, default=0.9)
    p.add_argument("--ctr-box-dilation", type=float, default=1.2)
    p.add_argument("--ctr-min-blob-area", type=int, default=64)
    p.add_argument("--ctr-max-blobs", type=int, default=64)
    p.add_argument("--iou-match-thr", type=float, default=0.3)
    p.add_argument("--min-blob-area", type=int, default=32)
    p.add_argument("--no-iou-align", action="store_true")

    return p.parse_args()


def _save_gray(path: Path, arr: np.ndarray) -> None:
    """[0,1] float 或 {0,1} mask → 8bit 灰度 PNG。"""
    cv2.imwrite(str(path), (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8))


def _process_one_pair(
    processor: "Sam3Processor",
    path_a: Path,
    path_b: Path,
    args: argparse.Namespace,
    prompt_a_eff: str,
    prompt_b_raw: str,
    prompts_a: list[str],
    prompts_b: list[str],
) -> tuple[np.ndarray, dict[str, object]]:
    """单对分发：binary → sparse track 管线，transition → dense response 管线。返回 (final01, out_dict)。"""
    if args.mode == "binary":
        out = sparse_track._forward_one_pair(processor, path_a, path_b, args, prompt_a_eff, prompt_b_raw)
    else:
        out = _forward_one_pair_transition(processor, path_a, path_b, args, prompts_a, prompts_b)
    return out["final01"].astype(np.uint8), out


def _spawn_workers_and_wait(gpu_ids: list[str], log_prefix: str) -> int:
    """**父进程**：按 ``gpu_ids`` 的卡数 spawn N 个 worker 子进程，自己只阻塞等待。

    每个 worker 子进程：
      - ``CUDA_VISIBLE_DEVICES=<single id>``：独占该 worker 对应的物理卡
      - 环境变量 ``_TRACE_RANK=R`` / ``_TRACE_WORLD_SIZE=N``：触发 worker 模式
        （main() 据此进入数据切片分支）
      - 环境变量 ``_TRACE_RANK=R``：使 sparse track 模块顶层的 ``_apply_cuda_visible_from_argv``
        跳过 argv 解析（否则 sparse track 会把 --gpus 重新覆盖到 CUDA_VISIBLE_DEVICES）
      - 命令行参数 ``sys.argv`` 原封不动透传：worker 看到一模一样的 args，行为一致

    父进程**不**调用 ``build_sam3_image_model``、不分配任何 CUDA 资源，纯阻塞 ``Popen.wait()``。

    Returns:
        0 全部 worker 成功；1 任一 worker 非 0 退出
    """
    import subprocess
    n = len(gpu_ids)
    print(
        f"{log_prefix} 检测到 {n} 张可见 GPU ({','.join(gpu_ids)}) → "
        f"自动 spawn {n} 个 worker 并行（数据并行，每 worker 独占 1 卡）"
    )
    procs: list[tuple[int, str, "subprocess.Popen"]] = []
    for r, gid in enumerate(gpu_ids):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gid         # worker 只看到自己那张卡
        env["_TRACE_RANK"] = str(r)             # dense response worker 模式开关 + rank
        env["_TRACE_WORLD_SIZE"] = str(n)
        cmd = [sys.executable] + sys.argv         # 原样透传 CLI
        p = subprocess.Popen(cmd, env=env)
        procs.append((r, gid, p))
        print(f"{log_prefix}   spawned worker rank={r} on physical GPU {gid} pid={p.pid}")
    failed: list[tuple[int, str, int]] = []
    for r, gid, p in procs:
        rc = p.wait()
        if rc != 0:
            failed.append((r, gid, rc))
    if failed:
        msg = "  ".join(f"r{r}(gpu{g})→exit{rc}" for r, g, rc in failed)
        print(f"{log_prefix} 部分 worker 失败: {msg}")
        return 1
    print(f"{log_prefix} 全部 {n} 个 worker 完成 ✓")
    return 0


def main() -> None:
    """入口：单对模式写完整中间结果；批量模式只写 final 掩膜 + ``batch_run_config.txt``。

    多卡数据并行（**自动**，与 sparse track 同模式）：
      - 父进程检测 ``CUDA_VISIBLE_DEVICES`` 中的卡数 N → 若 N>1 且批量目录模式，自动 spawn worker
      - 单对图模式或 N=1 → 退化为原单进程串行
      - worker 之间通过 ``_TRACE_RANK`` / ``_TRACE_WORLD_SIZE`` 协调 stride 切片
    """
    args = parse_args()

    # ----- 角色：父进程 vs worker -----
    is_worker = "_TRACE_RANK" in os.environ
    if not is_worker:
        if args.gpus is not None and str(args.gpus).strip() != "":
            os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpus).strip()
        elif args.gpu is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(int(args.gpu))

    cvd_raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpu_ids = [g.strip() for g in cvd_raw.split(",") if g.strip()]

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pa = Path(args.img_a).expanduser().resolve()
    pb = Path(args.img_b).expanduser().resolve()
    if not pa.exists() or not pb.exists():
        raise FileNotFoundError(f"路径不存在: {pa} 或 {pb}")
    if pa.is_dir() != pb.is_dir():
        raise ValueError("-a 与 -b 必须同为目录或同为图像文件。")
    batch_mode = pa.is_dir()

    # ----- prompt 校验 -----
    prompt_b_raw = (args.prompt_b or "").strip()
    if not prompt_b_raw:
        raise ValueError("--prompt-b 不能为空")
    prompt_a_raw = (args.prompt_a or "").strip()

    if args.mode == "transition":
        if not prompt_a_raw:
            raise ValueError(
                "transition 模式必须显式提供 --prompt-a（'从'类，如 grassland）。"
                "同类二值变化请改用 --mode binary。"
            )
        if prompt_a_raw == prompt_b_raw:
            raise ValueError(
                "transition 模式下 --prompt-a 与 --prompt-b 不能相同（A→B 需两类不同），"
                "否则静态抑制项恒为 0 → 全黑。"
            )

    # ----- 模式相关变量（校验后按需计算）-----
    if args.mode == "binary":
        prompt_a_eff = prompt_a_raw if prompt_a_raw else prompt_b_raw
        prompts_a: list[str] = []
        prompts_b: list[str] = []
    else:
        prompt_a_eff = ""
        prompts_a = _split_prompts(prompt_a_raw)
        prompts_b = _split_prompts(prompt_b_raw)

    # ----- 父进程 + 批量 + 多卡 → spawn workers -----
    if not is_worker and len(gpu_ids) > 1 and batch_mode:
        rc = _spawn_workers_and_wait(gpu_ids, "[TRACE-DenseResponse]")
        sys.exit(rc)

    # ----- 父进程 + 单对 + 多卡 → 警告 -----
    if not is_worker and len(gpu_ids) > 1 and not batch_mode:
        print(
            f"[TRACE-DenseResponse][WARN] CUDA_VISIBLE_DEVICES={cvd_raw} 含 {len(gpu_ids)} 张卡，"
            f"但单对图模式无法并行；只用 GPU {gpu_ids[0]}"
        )
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids[0]

    # ----- rank / world_size -----
    if is_worker:
        rk = int(os.environ["_TRACE_RANK"])
        ws = int(os.environ["_TRACE_WORLD_SIZE"])
        if ws < 1 or rk < 0 or rk >= ws:
            raise ValueError(f"非法 worker rank/world_size: rk={rk} ws={ws}")
    else:
        rk = 0
        ws = 1
    log_prefix = "[TRACE-DenseResponse]" if ws == 1 else f"[TRACE-DenseResponse][r{rk}/{ws}]"

    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, ""):
        print(f"{log_prefix} CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")
    if str(device).startswith("cuda") and torch.cuda.is_available():
        print(f"{log_prefix} torch uses index 0 -> {torch.cuda.get_device_name(0)}")

    print(f"{log_prefix} mode={args.mode}  device={device}  ckpt={args.sam_ckpt}  conf={args.conf}")
    if args.mode == "transition":
        fuse_parts = ["P_A1·P_B2"]
        if args.trans_suppress_static:
            fuse_parts.append("ReLU(ΔB)·ReLU(ΔA)")
        if args.trans_use_vissim:
            fuse_parts.append("(1-vis_sim)")
        print(
            f"{log_prefix} A={prompts_a}  B={prompts_b}  agg={args.field_agg}"
            f"  fuse: {' · '.join(fuse_parts)}"
            f"  thr={args.trans_thr}  open={args.trans_open_ksize}  min_area={args.trans_min_area}"
            f"  refine={'ON' if args.trans_refine else 'OFF'}"
        )

    model = build_sam3_image_model(
        bpe_path=None, device=device, eval_mode=True, checkpoint_path=args.sam_ckpt,
        load_from_HF=False, enable_segmentation=True, enable_inst_interactivity=False,
        compile=False,
    )
    processor = Sam3Processor(model, device=device, confidence_threshold=args.conf)

    # ========== 单对 ==========
    if not batch_mode:
        final01, out = _process_one_pair(
            processor, pa, pb, args, prompt_a_eff, prompt_b_raw, prompts_a, prompts_b,
        )
        if args.mode == "transition":
            for key in ("P_A1", "P_B2", "P_A2", "P_B1"):
                _save_gray(out_dir / f"{pa.stem}_{key}.png", out[key])
            _save_gray(out_dir / f"{pa.stem}_score.png", out["score"])
            _st = lambda a: f"max={float(a.max()):.3f} mean={float(a.mean()):.4f}"
            print(f"{log_prefix}[diag] P_A1 {_st(out['P_A1'])} | P_B2 {_st(out['P_B2'])}"
                  f" | P_A2 {_st(out['P_A2'])} | P_B1 {_st(out['P_B1'])}")
            print(f"{log_prefix}[diag] score {_st(out['score'])}  (thr={args.trans_thr})")
        cv2.imwrite(str(out_dir / f"{pa.stem}_final.png"), final01 * 255)
        print(f"{log_prefix} 单对完成 → {out_dir}  change_ratio={float(final01.mean()):.4f}")
        return

    # ========== 批量目录 ==========
    pairs_full = sparse_track._list_paired_image_paths(pa, pb)
    if ws > 1:
        pairs = pairs_full[rk::ws]
        print(
            f"{log_prefix} 批量模式: 全量 {len(pairs_full)} 对 → 本 rank 切到 {len(pairs)} 对"
            f" (stride={ws}, offset={rk}) -> {out_dir}"
        )
    else:
        pairs = pairs_full
        print(f"{log_prefix} 批量: {len(pairs)} 对；仅写与 -a 同名 final 掩膜 → {out_dir}")

    n_ok = n_fail = n_empty = 0
    t_batch0 = time.perf_counter()
    if tqdm is not None:
        desc = f"dense response {args.mode}" + (f" r{rk}/{ws}" if ws > 1 else "")
        pbar = tqdm(pairs, desc=desc, unit="pair", dynamic_ncols=True,
                    **(dict(position=rk, leave=True) if ws > 1 else {}))
    else:
        pbar = pairs

    for ipa, ipb in pbar:
        t_pair0 = time.perf_counter()
        try:
            final01, _ = _process_one_pair(
                processor, ipa, ipb, args, prompt_a_eff, prompt_b_raw, prompts_a, prompts_b,
            )
        except Exception as err:
            n_fail += 1
            msg = f"[Error] 跳过 {ipa.name}: {err}"
            tqdm.write(msg) if tqdm else print(msg)
            done = n_ok + n_fail
            succ = (100.0 * n_ok / done) if done else 0.0
            if tqdm:
                pbar.set_postfix(ok=n_ok, fail=n_fail, succ_pct=f"{succ:.2f}%", refresh=True)
            continue
        cv2.imwrite(str(out_dir / ipa.name), final01 * 255)
        n_ok += 1
        if not np.any(final01):
            n_empty += 1
        dt = time.perf_counter() - t_pair0
        done = n_ok + n_fail
        succ = (100.0 * n_ok / done) if done else 0.0
        if tqdm:
            pbar.set_postfix(
                ok=n_ok, fail=n_fail, empty=n_empty,
                succ_pct=f"{succ:.2f}%", last_s=f"{dt:.3f}", refresh=True,
            )

    total_s = time.perf_counter() - t_batch0
    n_pairs_local = len(pairs)
    succ_pair_pct = 100.0 * n_ok / max(1, n_pairs_local)

    config_name = "batch_run_config.txt" if ws == 1 else f"batch_run_config.rank{rk}of{ws}.txt"
    (out_dir / config_name).write_text(
        f"mode=batch (dense response: {args.mode})\n"
        f"world_size={ws}  rank={rk}  shard_stride={ws}  shard_offset={rk}\n"
        f"dir_a={str(pa)!r}\n"
        f"dir_b={str(pb)!r}\n"
        f"n_pairs_global={len(pairs_full)}  n_pairs_this_rank={n_pairs_local}  "
        f"n_written={n_ok}  n_fail={n_fail}  n_empty={n_empty}\n"
        f"success_pct_of_pairs_this_rank={succ_pair_pct:.4f}\n"
        f"total_sec_this_rank={total_s:.6f}\n"
        f"mean_sec_per_pair_this_rank={total_s / max(1, n_pairs_local):.6f}\n"
        f"prompt_a={prompts_a!r}\n"
        f"prompt_b={prompts_b!r}\n"
        f"prompt_a_raw={prompt_a_raw!r}  prompt_b_raw={prompt_b_raw!r}\n"
        f"device={device}\n"
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')!r}\n"
        f"conf={args.conf}\n"
        f"field_agg={args.field_agg}\n"
        f"trans_thr={args.trans_thr}  trans_suppress_static={args.trans_suppress_static}"
        f"  trans_use_vissim={args.trans_use_vissim}\n"
        f"trans_open_ksize={args.trans_open_ksize}  trans_min_area={args.trans_min_area}"
        f"  trans_refine={args.trans_refine}  trans_refine_iou={args.trans_refine_iou}\n"
        f"feat_multiscale={bool(args.feat_multiscale)}  "
        f"feat_unchanged_thr={args.feat_unchanged_thr}\n"
        f"no_ctr={args.no_ctr}  ctr_mode={args.ctr_mode!r}  ctr_iou_thr={args.ctr_iou_thr}\n",
        encoding="utf-8",
    )
    print(
        f"{log_prefix} 批量完成: 本 rank 成功 {n_ok}/{n_pairs_local}"
        f" (全量 {len(pairs_full)})  失败 {n_fail}  空掩膜 {n_empty}"
        f"  成功率 {succ_pair_pct:.2f}%  总耗时 {total_s:.3f}s"
        f"  均对 {total_s / max(1, n_pairs_local):.3f}s/对  -> {out_dir}"
    )
    if n_ok and n_empty == n_ok:
        print(f"{log_prefix}[WARN] 全部输出为空掩膜（全黑）。多半是 --prompt-a/b 分场太弱"
              "或 --trans-thr 过高；先用单对模式看 [diag] 的 P_*/score 量级再定位。")


if __name__ == "__main__":
    main()
