#!/usr/bin/env python3
"""Sparse-track utilities for instance-based change mining and re-prompting."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _apply_cuda_visible_from_argv() -> None:
    """在 import torch **之前**解析 ``--gpu`` / ``--gpus`` 并设置 ``CUDA_VISIBLE_DEVICES``。

    PyTorch 在首次 CUDA 初始化时固定可见设备列表；若在 argparse 之后才设环境变量，进程仍占
    默认卡。因此模块顶层手扫 ``sys.argv``。

    多卡 worker 子进程（``_TRACE_RANK`` 已注入）跳过：父进程 spawn 时已显式给该 worker
    设了 ``CUDA_VISIBLE_DEVICES=<single id>``，再用 argv 里的 ``--gpus 0,1,...`` 覆盖会让
    每个 worker 都重新看到全部卡，多卡并行 → 全在卡 0 上挤。
    """
    if "_TRACE_RANK" in os.environ:
        return
    argv = sys.argv[1:]
    gpus: str | None = None
    gpu_id: int | None = None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--gpus" and i + 1 < len(argv):
            gpus = argv[i + 1].strip()
            i += 2
            continue
        if a.startswith("--gpus="):
            gpus = a.split("=", 1)[1].strip()
            i += 1
            continue
        if a == "--gpu" and i + 1 < len(argv):
            gpu_id = int(argv[i + 1])
            i += 2
            continue
        if a.startswith("--gpu="):
            gpu_id = int(a.split("=", 1)[1].strip())
            i += 1
            continue
        i += 1
    if gpus is not None and gpus != "":
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus
    elif gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)


_apply_cuda_visible_from_argv()

import cv2
import numpy as np
import time
import torch
import torch.nn.functional as F
from PIL import Image

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None  # type: ignore[misc, assignment]

from .sam3_backend import Sam3Processor, build_sam3_image_model


# ----------------------- 通用 IO -----------------------


def _pil_to_chw01(path: Path) -> torch.Tensor:
    """读图 → RGB → ``float32`` ``[0,1]`` → ``(1, 3, H, W)``。"""
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def _to_numpy_mask(m: torch.Tensor | np.ndarray, idx: int) -> np.ndarray:
    """取第 ``idx`` 个实例掩膜，压成 ``(H,W) uint8 {0,1}``。"""
    if torch.is_tensor(m):
        x = m[idx].detach().float().cpu().numpy()
    else:
        x = np.asarray(m[idx], dtype=np.float32)
    if x.ndim == 3 and x.shape[0] == 1:
        x = x[0]
    if x.ndim != 2:
        raise ValueError(f"Unexpected mask slice shape: {x.shape}")
    return (x > 0.5).astype(np.uint8)


# ----------------------- SAM3 文本分支推理 -----------------------


def _sam3_run(
    processor: Sam3Processor,
    image_rgb: Image.Image,
    prompt: str,
    only_best: bool,
) -> tuple[np.ndarray, int, dict]:
    """跑一次 SAM3 文本分支前向，并返回携带 ``backbone_out`` 的 ``state``。

    Returns:
        union: ``(H, W) uint8 {0,1}`` 并集掩膜
        n: 实例数
        state: SAM3 内部状态，``state["backbone_out"]`` 含 ``vision_features`` 与 ``backbone_fpn``
    """
    if isinstance(image_rgb, Image.Image):
        image_rgb = image_rgb.copy()
    state = processor.set_image(image_rgb)
    state = processor.set_text_prompt(prompt, state)
    masks = state.get("masks")
    scores = state.get("scores")

    h, w = image_rgb.size[1], image_rgb.size[0]
    if masks is None:
        return np.zeros((h, w), dtype=np.uint8), 0, state
    if torch.is_tensor(masks):
        empty = masks.shape[0] == 0
    else:
        empty = len(masks) == 0
    if empty:
        return np.zeros((h, w), dtype=np.uint8), 0, state

    n = int(masks.shape[0])
    if only_best and n > 1 and scores is not None:
        if torch.is_tensor(scores):
            idxs = [int(torch.argmax(scores).item())]
        else:
            idxs = [int(np.argmax(np.asarray(scores)))]
    else:
        idxs = list(range(n))

    union = np.zeros((h, w), dtype=np.uint8)
    for i in idxs:
        union = np.clip(union + _to_numpy_mask(masks, i), 0, 1).astype(np.uint8)
    return union, len(idxs), state


def _l2_normalize(t: torch.Tensor, dim: int) -> torch.Tensor:
    return t / (t.norm(p=2, dim=dim, keepdim=True) + 1e-6)


def _collect_vision_features(state: dict, multiscale: bool) -> list[torch.Tensor]:
    """从 ``state["backbone_out"]`` 收集视觉特征列表，每个形如 ``(1, C_l, H_l, W_l)``。"""
    bo = state["backbone_out"]
    feats: list[torch.Tensor] = []
    fpn = bo.get("backbone_fpn", None)
    if multiscale and isinstance(fpn, (list, tuple)) and len(fpn) > 0:
        for x in fpn:
            if torch.is_tensor(x) and x.dim() == 4:
                feats.append(x.detach().to(torch.float32))
    if not feats:
        deep = None
        if "vision_features" in bo and torch.is_tensor(bo["vision_features"]):
            deep = bo["vision_features"]
        elif isinstance(fpn, (list, tuple)) and len(fpn) > 0 and torch.is_tensor(fpn[-1]):
            deep = fpn[-1]
        if deep is None:
            raise RuntimeError("backbone_out 中既无 vision_features 也无 backbone_fpn。")
        if deep.dim() != 4:
            raise RuntimeError(f"vision feature 维度异常: {tuple(deep.shape)}")
        feats.append(deep.detach().to(torch.float32))
    return feats


# ----------------------- 视觉自相似 unchanged_conf -----------------------


def _build_unchanged_conf(
    state_a: dict,
    state_b: dict,
    out_hw: tuple[int, int],
    multiscale: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """逐层 cosine 上采到原图后求平均 → ``vis_sim ∈ [0, 1]``。"""
    h, w = out_hw
    feats_a = _collect_vision_features(state_a, multiscale=multiscale)
    feats_b = _collect_vision_features(state_b, multiscale=multiscale)
    if len(feats_a) != len(feats_b):
        feats_a = feats_a[-1:]
        feats_b = feats_b[-1:]

    sim_full_sum: torch.Tensor | None = None
    n_layers = 0
    for fa, fb in zip(feats_a, feats_b):
        if fa.shape[1] != fb.shape[1]:
            continue
        if fa.shape[-2:] != fb.shape[-2:]:
            fb = F.interpolate(fb, size=fa.shape[-2:], mode="bilinear", align_corners=False)
        fa_n = _l2_normalize(fa, dim=1)
        fb_n = _l2_normalize(fb, dim=1)
        cos_l = (fa_n * fb_n).sum(dim=1).clamp(-1.0, 1.0).clamp_min(0.0)
        cos_full = F.interpolate(
            cos_l.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False
        ).squeeze(1).squeeze(0)
        sim_full_sum = cos_full if sim_full_sum is None else sim_full_sum + cos_full
        n_layers += 1

    if sim_full_sum is None or n_layers == 0:
        raise RuntimeError("两期之间没有可比较的视觉特征层。")
    vis_sim_full = (sim_full_sum / float(n_layers)).clamp(0.0, 1.0)
    arr = vis_sim_full.cpu().numpy().astype(np.float32)
    return arr, arr.copy()


# ----------------------- 阶段 1：vis_sim 连通域剔除 -----------------------


def _remove_xor_components_by_feature(
    xor_res: np.ndarray,
    unchanged_conf: np.ndarray,
    feat_thr: float,
    min_area: int,
) -> tuple[np.ndarray, np.ndarray]:
    """对 ``change_xor`` 做 8 连通域分解，按域决定是否保留。

    规则：面积 < ``min_area`` 视作椒盐丢弃；域内 vis_sim 均值 ≥ ``feat_thr`` → 整域剔除（认为
    特征仍一致，是边界抖动/碎片化导致的假 XOR）；否则保留。

    Returns:
        kept: 剔除后剩余的候选变化
        removed: 被本阶段剔除的部分（可视化用）
    """
    x = (xor_res > 0).astype(np.uint8)
    kept = np.zeros_like(x, dtype=np.uint8)
    removed = np.zeros_like(x, dtype=np.uint8)
    if not np.any(x):
        return kept, removed
    num, labels = cv2.connectedComponents(x)
    for i in range(1, num):
        comp = labels == i
        a = int(comp.sum())
        if a < min_area:
            continue
        mean_conf = float(unchanged_conf[comp].mean())
        if mean_conf >= feat_thr:
            removed[comp] = 1
        else:
            kept[comp] = 1
    return kept, removed


# ----------------------- 阶段 2：Cross-Temporal Re-prompting -----------------------


def _reset_geom_keep_text(state: dict) -> None:
    """**轻量重置**：清掉几何 prompt 与上一次 grounding 结果，但**保留**
    ``backbone_out["language_features"]`` 等文本特征。

    与 ``processor.reset_all_prompts`` 的关键差异：``reset_all_prompts`` 会把 language_*
    一并删掉，从而触发后续 ``add_geometric_prompt`` 注入 ``"visual"`` 占位 → 退化为类别无
    关分割（实测 F1 大幅下降）。本函数仅清理几何与结果字段，让 ``add_geometric_prompt``
    复用之前 ``set_text_prompt(prompt)`` 缓存好的文本特征，从而走 **text+box 联合 prompt**
    路径——既保留语义类别约束，又获得 bbox 的空间先验，避免在「真新增」候选上误判伪变化。
    """
    keys_to_del = ["geometric_prompt", "boxes", "masks", "masks_logits", "scores"]
    for key in keys_to_del:
        if key in state:
            del state[key]


def _extract_blobs_with_bbox(
    mask_uint8: np.ndarray,
    min_area: int,
    max_blobs: int | None,
) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
    """连通域分解 → 列表 of (bool mask, bbox=(x0, y0, x1, y1))。

    若 ``max_blobs`` 设定且数量超出，按面积从大到小保留 top-k（小目标优先级低，避免碎渣消耗
    过多 grounding 前向）。
    """
    x = (mask_uint8 > 0).astype(np.uint8)
    if not np.any(x):
        return []
    num, labels = cv2.connectedComponents(x)
    items: list[tuple[int, np.ndarray, tuple[int, int, int, int]]] = []
    for i in range(1, num):
        comp = labels == i
        a = int(comp.sum())
        if a < min_area:
            continue
        ys, xs = np.where(comp)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        items.append((a, comp, (x0, y0, x1, y1)))
    items.sort(key=lambda t: t[0], reverse=True)
    if max_blobs is not None and max_blobs > 0:
        items = items[:max_blobs]
    return [(comp, bbox) for _, comp, bbox in items]


def _bbox_to_cxcywh_norm(
    bbox: tuple[int, int, int, int],
    img_h: int,
    img_w: int,
    dilation: float,
) -> list[float]:
    """``(x0,y0,x1,y1)`` 像素 bbox → 膨胀 ``dilation`` 倍 → ``[cx,cy,w,h]`` 归一化 ``[0,1]``。

    Box 经一次膨胀（默认 1.2x）后再归一化，给 SAM3 一个略宽松的关注区，避免紧 box 把目标边界
    的真信号切掉；裁剪到 ``[0, 1]`` 防越界。
    """
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    w = max(1.0, (x1 - x0)) * dilation
    h = max(1.0, (y1 - y0)) * dilation
    cx_n = float(np.clip(cx / float(img_w), 0.0, 1.0))
    cy_n = float(np.clip(cy / float(img_h), 0.0, 1.0))
    w_n = float(np.clip(w / float(img_w), 1e-4, 1.0))
    h_n = float(np.clip(h / float(img_h), 1e-4, 1.0))
    return [cx_n, cy_n, w_n, h_n]


def _ctr_reprompt_blobs(
    processor: Sam3Processor,
    state_target: dict,
    blobs: list[tuple[np.ndarray, tuple[int, int, int, int]]],
    img_hw: tuple[int, int],
    box_dilation: float,
    iou_thr: float,
    ctr_mode: str = "text+box",
) -> tuple[np.ndarray, list[dict], np.ndarray]:
    """对 ``blobs`` 在 ``state_target`` 影像上做反向 prompt 自验证。

    模式 (``ctr_mode``)
    -------------------
    - ``"text+box"``（默认，**唯一推荐**）：只清几何 prompt + 上次结果，**保留** state 中
      ``language_features``（即原始 ``set_text_prompt(prompt)`` 缓存的"building"特征），再
      叠加 bbox 空间先验。SAM3 ``presence`` 头会因类别不匹配而拒绝输出，T1 真为空地时返回
      空 mask → IoU=0 → 候选保留为真变化。
    - ``"box"``（仅作 ablation 复现失败模式）：完整 ``reset_all_prompts`` 清掉文本，让
      processor 退到 ``"visual"`` 占位 → SAM3 沦为类别无关分割器 → 真新增极易被误删（F1
      崩盘）。

    其余实现要点
    ------------
    - 仅复用 ``state["backbone_out"]`` 的视觉骨干输出；每个 blob 走一次 grounding 头，
      不做 backbone 重计算。
    - 召回 mask 与 candidate blob 做 IoU；若 ≥ ``iou_thr`` 即判为「原本就在那」→ 伪变化。

    Returns:
        false_alarm: ``(H, W) uint8`` 被验证为伪变化的整块并集
        records: 每个 blob 的诊断 dict（best_iou, n_returned, area, bbox 等）
        retrieved_union: 反向 prompt 实际召回的 mask 像素并集（仅可视化用，不参与决策）
    """
    h, w = img_hw
    false_alarm = np.zeros((h, w), dtype=np.uint8)
    retrieved_union = np.zeros((h, w), dtype=np.uint8)
    records: list[dict] = []
    if not blobs:
        return false_alarm, records, retrieved_union

    for k, (comp, bbox) in enumerate(blobs):
        box_norm = _bbox_to_cxcywh_norm(bbox, h, w, box_dilation)

        # 关键：text+box 走 _reset_geom_keep_text 保留语义类别约束；box 走 reset_all_prompts
        # 退到 visual 占位文本（仅 ablation 用）。
        try:
            if ctr_mode == "text+box":
                _reset_geom_keep_text(state_target)
            elif ctr_mode == "box":
                processor.reset_all_prompts(state_target)
            else:
                raise ValueError(f"未知 ctr_mode={ctr_mode!r}，应为 'text+box' 或 'box'")
            state_target = processor.add_geometric_prompt(box_norm, True, state_target)
        except Exception as err:
            records.append({
                "blob_idx": k,
                "area": int(comp.sum()),
                "bbox": bbox,
                "box_norm": box_norm,
                "n_returned": 0,
                "best_iou": 0.0,
                "verified_false_alarm": False,
                "error": repr(err),
            })
            continue

        masks = state_target.get("masks")
        n_inst = 0
        if masks is not None:
            if torch.is_tensor(masks):
                n_inst = int(masks.shape[0])
            else:
                n_inst = len(masks)

        best_iou = 0.0
        if n_inst > 0:
            comp_b = comp.astype(bool)
            for i in range(n_inst):
                m = _to_numpy_mask(masks, i).astype(bool)
                # 召回 mask 像素只在 blob 包络框附近有效；这里直接对整图算 IoU 即可
                inter = int(np.logical_and(m, comp_b).sum())
                if inter == 0:
                    continue
                union = int(np.logical_or(m, comp_b).sum())
                if union == 0:
                    continue
                iou = float(inter) / float(union)
                if iou > best_iou:
                    best_iou = iou
                # 记录所有召回 mask 到 retrieved_union（debug 用）
                retrieved_union[m] = 1

        verified = best_iou >= iou_thr
        if verified:
            false_alarm[comp] = 1

        records.append({
            "blob_idx": k,
            "area": int(comp.sum()),
            "bbox": bbox,
            "box_norm": box_norm,
            "n_returned": n_inst,
            "best_iou": float(best_iou),
            "verified_false_alarm": bool(verified),
        })
    return false_alarm, records, retrieved_union


def _apply_ctr_to_xor_components(
    xor_in: np.ndarray,
    false_alarm_union: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """把 CTR 的 false_alarm（已是按 blob 整块）从 ``xor_in`` 中刨掉。

    实现层面 false_alarm_union 的连通域就来自 xor_in 的 blob 选择，二者像素层面对齐——
    所以一次 ``& ~false_alarm`` 就够了，无需再扫一遍连通域。

    Returns:
        kept: CTR 后剩余候选变化
        removed: 被 CTR 剔除的整块（与 false_alarm_union 等价，单独返回是为了和 vis_sim
                 阶段 ``_remove_xor_components_by_feature`` 的 (kept, removed) 接口保持
                 对称，便于上层统一打印 / 写图）
    """
    src = (xor_in > 0).astype(bool)
    fa = (false_alarm_union > 0).astype(bool)
    removed = (src & fa).astype(np.uint8)
    kept = (src & ~fa).astype(np.uint8)
    return kept, removed


# ----------------------- 阶段 3：图斑级 IoU 残差对齐 -----------------------


def _blob_iou(reg_a: np.ndarray, reg_b: np.ndarray) -> float:
    """两个二值区域的 IoU。"""
    inter = np.logical_and(reg_a, reg_b).sum(dtype=np.int64)
    if inter == 0:
        return 0.0
    union = np.logical_or(reg_a, reg_b).sum(dtype=np.int64)
    if union == 0:
        return 0.0
    return float(inter) / float(union)


def _matched_blobs_union_iou(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    iou_thr: float,
    min_blob_area: int,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """图斑级贪心 IoU 匹配，返回 ``matched_a ∪ matched_b`` 像素并集。"""
    h, w = mask_a.shape
    ma = (mask_a > 0).astype(np.uint8)
    mb = (mask_b > 0).astype(np.uint8)
    nla, lab_a = cv2.connectedComponents(ma)
    nlb, lab_b = cv2.connectedComponents(mb)

    blobs_a: list[np.ndarray] = []
    for i in range(1, nla):
        r = lab_a == i
        if int(r.sum()) >= min_blob_area:
            blobs_a.append(r)
    blobs_b: list[np.ndarray] = []
    for j in range(1, nlb):
        r = lab_b == j
        if int(r.sum()) >= min_blob_area:
            blobs_b.append(r)

    za = np.zeros((h, w), dtype=np.uint8)
    zb = np.zeros((h, w), dtype=np.uint8)
    if not blobs_a or not blobs_b:
        return za, 0, za.copy(), zb.copy()

    pairs: list[tuple[float, int, int]] = []
    for ia, ra in enumerate(blobs_a):
        for ib, rb in enumerate(blobs_b):
            iou = _blob_iou(ra, rb)
            if iou >= iou_thr:
                pairs.append((iou, ia, ib))
    pairs.sort(key=lambda t: t[0], reverse=True)

    used_a: set[int] = set()
    used_b: set[int] = set()
    matched_a = np.zeros((h, w), dtype=bool)
    matched_b = np.zeros((h, w), dtype=bool)
    n_match = 0
    for iou, ia, ib in pairs:
        if ia in used_a or ib in used_b:
            continue
        used_a.add(ia)
        used_b.add(ib)
        matched_a |= blobs_a[ia]
        matched_b |= blobs_b[ib]
        n_match += 1

    matched_union = np.logical_or(matched_a, matched_b).astype(np.uint8)
    return matched_union, n_match, matched_a.astype(np.uint8), matched_b.astype(np.uint8)


# ----------------------- 文件 IO -----------------------


_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"})


def _collect_named_images(folder: Path) -> dict[str, Path]:
    by_name: dict[str, Path] = {}
    for p in sorted(folder.iterdir()):
        if not p.is_file():
            continue
        if p.suffix.lower() not in _IMAGE_EXTS:
            continue
        if p.name in by_name:
            print(f"[Warn] 目录 {folder} 内重复文件名 {p.name}，保留 {by_name[p.name]}")
            continue
        by_name[p.name] = p
    return by_name


def _list_paired_image_paths(dir_a: Path, dir_b: Path) -> list[tuple[Path, Path]]:
    ma = _collect_named_images(dir_a)
    mb = _collect_named_images(dir_b)
    common = sorted(set(ma.keys()) & set(mb.keys()))
    only_a = set(ma.keys()) - set(mb.keys())
    only_b = set(mb.keys()) - set(ma.keys())
    if only_a:
        print(f"[Warn] 仅在 -a 目录出现的文件（跳过）: {len(only_a)} 个")
    if only_b:
        print(f"[Warn] 仅在 -b 目录出现的文件（跳过）: {len(only_b)} 个")
    if not common:
        raise FileNotFoundError(
            f"两目录无同名可配对图像（后缀 {_IMAGE_EXTS}）: {dir_a} 与 {dir_b}"
        )
    return [(ma[n], mb[n]) for n in common]


# ----------------------- 单对处理（sparse track 三层串联） -----------------------


def _forward_one_pair(
    processor: Sam3Processor,
    path_a: Path,
    path_b: Path,
    args: argparse.Namespace,
    prompt_a_eff: str,
    prompt_b: str,
) -> dict[str, object]:
    """单对图像的完整 sparse track 前向：SAM3 → vis_sim → **CTR re-prompt** → IoU 残差。

    数据流::
        1) 读 T1/T2 → 必要时 resize T2 到 T1
        2) ``_sam3_run`` ×2 → mask_a/mask_b + state_a/state_b（含 backbone_out 缓存）
        3) ``change_xor = ma XOR mb``；overlap_ab = ma & mb
        4) ``_build_unchanged_conf`` → vis_sim
        5) **阶段 1**：``_remove_xor_components_by_feature`` → kept_after_vis（vis_sim 高的整域剔除）
        6) **阶段 2 (CTR)**：在 kept_after_vis 上分 appeared / disappeared 两路连通域：
            - appeared 候选 = kept ∩ (~ma) ∩ mb → 反向 prompt T1 (state_a)
            - disappeared 候选 = kept ∩ ma ∩ (~mb) → 反向 prompt T2 (state_b)
            - 任一方向 IoU ≥ ctr_iou_thr 则整块剔除
        7) **阶段 3 (IoU 残差，可选)**：matched_same ∩ kept_after_ctr 整域 → 删
        8) final01 = kept_after_iou
    """
    # ----- (1) 读图 + 对齐分辨率 -----
    img_a01 = _pil_to_chw01(path_a)
    img_b01 = _pil_to_chw01(path_b)
    if img_a01.shape[-2:] != img_b01.shape[-2:]:
        img_b01 = F.interpolate(
            img_b01, size=img_a01.shape[-2:], mode="bilinear", align_corners=False
        )
    h0, w0 = int(img_a01.shape[-2]), int(img_a01.shape[-1])
    pil_a = Image.fromarray(
        (img_a01[0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    ).copy()
    pil_b = Image.fromarray(
        (img_b01[0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    ).copy()

    # ----- (2) SAM3 文本分支双向前向（缓存 state，便于 CTR 复用 backbone）-----
    mask_a, na, state_a = _sam3_run(processor, pil_a, prompt_a_eff, args.only_best)
    mask_b, nb, state_b = _sam3_run(processor, pil_b, prompt_b, args.only_best)

    ma = mask_a.astype(np.bool_)
    mb = mask_b.astype(np.bool_)
    overlap_ab = (ma & mb).astype(np.uint8)
    change_xor = (ma ^ mb).astype(np.uint8)

    # ----- (3,4) vis_sim（V1 阶段 1，零额外前向） -----
    unchanged_conf, vis_sim = _build_unchanged_conf(
        state_a=state_a,
        state_b=state_b,
        out_hw=(h0, w0),
        multiscale=bool(args.feat_multiscale),
    )
    feat_kept, feat_removed = _remove_xor_components_by_feature(
        xor_res=change_xor,
        unchanged_conf=unchanged_conf,
        feat_thr=float(args.feat_unchanged_thr),
        min_area=int(args.min_blob_area),
    )

    # ----- (5) CTR 反向 prompt（sparse track 阶段 2） -----
    # 注意：_ctr_reprompt_blobs 会调用 reset_all_prompts(state_*)，污染原 state 的 prompt
    # 字段（masks/scores/boxes/geometric_prompt/language_features 等会被重置或覆盖）。
    # 但 backbone_out 中的视觉特征键（vision_features / backbone_fpn）保留，故 vis_sim 必须
    # 在 CTR 之前完成；mask_a/mask_b 也已经 numpy 化，不依赖 state，可继续使用。
    ctr_records_a2t1: list[dict] = []
    ctr_records_b2t2: list[dict] = []
    ctr_appeared_fa = np.zeros((h0, w0), dtype=np.uint8)
    ctr_disappeared_fa = np.zeros((h0, w0), dtype=np.uint8)
    ctr_retrieved_t1 = np.zeros((h0, w0), dtype=np.uint8)
    ctr_retrieved_t2 = np.zeros((h0, w0), dtype=np.uint8)
    n_appeared_blobs = 0
    n_disappeared_blobs = 0
    n_appeared_fa_blobs = 0
    n_disappeared_fa_blobs = 0

    if not args.no_ctr:
        feat_kept_b = feat_kept.astype(bool)
        # appeared 候选：当前 vis_sim 后剩下的 XOR 中，仅存在于 T2 的部分
        appeared_pixels = (feat_kept_b & (~ma) & mb).astype(np.uint8)
        # disappeared 候选：当前 vis_sim 后剩下的 XOR 中，仅存在于 T1 的部分
        disappeared_pixels = (feat_kept_b & ma & (~mb)).astype(np.uint8)

        appeared_blobs = _extract_blobs_with_bbox(
            appeared_pixels,
            min_area=int(args.ctr_min_blob_area),
            max_blobs=(int(args.ctr_max_blobs) if args.ctr_max_blobs and args.ctr_max_blobs > 0 else None),
        )
        disappeared_blobs = _extract_blobs_with_bbox(
            disappeared_pixels,
            min_area=int(args.ctr_min_blob_area),
            max_blobs=(int(args.ctr_max_blobs) if args.ctr_max_blobs and args.ctr_max_blobs > 0 else None),
        )
        n_appeared_blobs = len(appeared_blobs)
        n_disappeared_blobs = len(disappeared_blobs)

        # appeared → 反向 prompt T1（state_a），按 --ctr-mode
        ctr_appeared_fa, ctr_records_a2t1, ctr_retrieved_t1 = _ctr_reprompt_blobs(
            processor=processor,
            state_target=state_a,
            blobs=appeared_blobs,
            img_hw=(h0, w0),
            box_dilation=float(args.ctr_box_dilation),
            iou_thr=float(args.ctr_iou_thr),
            ctr_mode=str(args.ctr_mode),
        )
        n_appeared_fa_blobs = sum(1 for r in ctr_records_a2t1 if r.get("verified_false_alarm"))

        # disappeared → 反向 prompt T2（state_b），按 --ctr-mode
        ctr_disappeared_fa, ctr_records_b2t2, ctr_retrieved_t2 = _ctr_reprompt_blobs(
            processor=processor,
            state_target=state_b,
            blobs=disappeared_blobs,
            img_hw=(h0, w0),
            box_dilation=float(args.ctr_box_dilation),
            iou_thr=float(args.ctr_iou_thr),
            ctr_mode=str(args.ctr_mode),
        )
        n_disappeared_fa_blobs = sum(1 for r in ctr_records_b2t2 if r.get("verified_false_alarm"))

    ctr_false_alarm = np.logical_or(ctr_appeared_fa, ctr_disappeared_fa).astype(np.uint8)
    ctr_kept, ctr_removed = _apply_ctr_to_xor_components(feat_kept, ctr_false_alarm)

    # ----- (6) IoU 残差（V1 阶段 3，兜底） -----
    if args.no_iou_align:
        matched_same = np.zeros((h0, w0), dtype=np.uint8)
        n_iou_pairs = 0
        final01 = ctr_kept.copy()
    else:
        matched_same, n_iou_pairs, _, _ = _matched_blobs_union_iou(
            mask_a, mask_b, float(args.iou_match_thr), int(args.min_blob_area)
        )
        x = (ctr_kept > 0).astype(np.uint8)
        if np.any(matched_same):
            num, labels = cv2.connectedComponents(x)
            keep = np.zeros_like(x, dtype=np.uint8)
            t = matched_same.astype(bool)
            for i in range(1, num):
                comp = labels == i
                if not np.any(comp & t):
                    keep[comp] = 1
            final01 = keep
        else:
            final01 = x

    # ----- (7) 拆 T1-only / T2-only 分量供 overlay -----
    fin = final01.astype(bool)
    a_not_b_f = (fin & ma & ~mb).astype(np.uint8)
    b_not_a_f = (fin & mb & ~ma).astype(np.uint8)

    return {
        "h0": h0,
        "w0": w0,
        "pil_a": pil_a,
        "pil_b": pil_b,
        "mask_a": mask_a,
        "mask_b": mask_b,
        "overlap_ab": overlap_ab,
        "change_xor": change_xor,
        "unchanged_conf": unchanged_conf,
        "vis_sim": vis_sim,
        "feat_kept": feat_kept,
        "feat_removed": feat_removed,
        # CTR 结果：分方向 false alarm + 召回 mask（debug）
        "ctr_appeared_fa": ctr_appeared_fa,
        "ctr_disappeared_fa": ctr_disappeared_fa,
        "ctr_false_alarm": ctr_false_alarm,
        "ctr_retrieved_t1": ctr_retrieved_t1,
        "ctr_retrieved_t2": ctr_retrieved_t2,
        "ctr_kept": ctr_kept,
        "ctr_removed": ctr_removed,
        "ctr_records_a2t1": ctr_records_a2t1,
        "ctr_records_b2t2": ctr_records_b2t2,
        "n_appeared_blobs": n_appeared_blobs,
        "n_disappeared_blobs": n_disappeared_blobs,
        "n_appeared_fa_blobs": n_appeared_fa_blobs,
        "n_disappeared_fa_blobs": n_disappeared_fa_blobs,
        # 最终
        "matched_same": matched_same,
        "final01": final01,
        "a_not_b_f": a_not_b_f,
        "b_not_a_f": b_not_a_f,
        "na": na,
        "nb": nb,
        "n_iou_pairs": n_iou_pairs,
    }


# ----------------------- CLI -----------------------


def parse_args() -> argparse.Namespace:
    """命令行：路径 / SAM3 / vis_sim / **CTR (sparse track 新增)** / IoU / 设备。"""
    _epilog = r"""
示例（sparse track 三层串联：vis_sim → CTR → IoU）:
  python -m trace_ovcd.sparse_track \
    -a .../WHU-CD/test/A/test_117.png -b .../WHU-CD/test/B/test_117.png \
    --prompt-b "building" --sam-ckpt .../sam3.pt -o ./demo_sparse_track_out

示例（关闭 CTR，回退到 V1，做 ablation 对照）:
  python -m trace_ovcd.sparse_track -a A.png -b B.png --prompt-b "building" \
    --no-ctr --sam-ckpt .../sam3.pt -o ./out_sparse_ablation

示例（仅 CTR，关掉 vis_sim 与 IoU）:
  python -m trace_ovcd.sparse_track -a A.png -b B.png --prompt-b "building" \
    --feat-unchanged-thr 1.01 --no-iou-align \
    --sam-ckpt .../sam3.pt -o ./out_sparse_ctr_only

批量:
  python -m trace_ovcd.sparse_track \
    -a .../WHU-CD/test/A -b .../WHU-CD/test/B \
    --prompt-b "building" --sam-ckpt .../sam3.pt -o ./batch_sparse

多卡数据并行（自动检测 CUDA_VISIBLE_DEVICES 中的卡数，自动 spawn N 个 worker 并等齐）:
  CUDA_VISIBLE_DEVICES=0,1,2,3 python -m trace_ovcd.sparse_track \
    -a .../LEVIR-CD/test/A -b .../LEVIR-CD/test/B \
    --prompt-b "building" --sam-ckpt .../sam3.pt -o ./batch_sparse_levir
  # 等价于：父进程检出 4 张卡 → 自动 fork 4 个 worker（每个独占 1 张卡，
  # 跨进程切 pairs[rank::4]）→ 共享 -o 目录写 mask；父进程阻塞到全部完成。
  # 仅批量目录模式生效；单对图模式自动忽略多卡。
"""
    p = argparse.ArgumentParser(
        description="TRACE sparse-track: vis_sim + Cross-Temporal Re-prompting (CTR) + IoU residual.",
        epilog=_epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--img-a", "-a", type=str, required=True, help="前时相 T1：单图或目录")
    p.add_argument("--img-b", "-b", type=str, required=True, help="后时相 T2：单图或目录")
    p.add_argument("--prompt-a", type=str, default=None, help="T1 文本；省略则与 --prompt-b 相同")
    p.add_argument("--prompt-b", type=str, required=True, help="T2 文本；省略 A 时也用作 T1")
    p.add_argument(
        "--sam-ckpt",
        type=str,
        default="./checkpoints/sam3.pt",
        help="SAM3 本地权重 .pt",
    )
    p.add_argument("--conf", type=float, default=0.35,
                   help="SAM3 instance confidence (default 0.35; dataset configs may set 0.15).")
    p.add_argument("--only-best", action="store_true", help="每期只保留分数最高的实例再并集")
    p.add_argument("--out-dir", "-o", type=str, default="./demo_sparse_track_out")
    p.add_argument("--device", type=str, default=None, help="cuda | cpu；默认自动")
    p.add_argument(
        "--gpu",
        type=int,
        default=None,
        metavar="ID",
        help="单卡指定（等价于 CUDA_VISIBLE_DEVICES=ID）；多卡请用环境变量 CUDA_VISIBLE_DEVICES=0,1,...",
    )
    p.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="多卡列表（等价于 CUDA_VISIBLE_DEVICES=...），如 '0,1,2'；批量模式会自动按卡数 spawn worker",
    )

    # ----- 阶段 1：vis_sim -----
    p.add_argument(
        "--feat-unchanged-thr",
        type=float,
        default=0.6,
        help="XOR 连通域内 vis_sim 均值 ≥ 该阈值则整块剔除（默认 0.6；设 1.01 等价关闭 vis_sim 阶段）",
    )
    feat_ms = p.add_mutually_exclusive_group()
    feat_ms.add_argument(
        "--feat-multiscale",
        dest="feat_multiscale",
        action="store_true",
        help="使用 backbone_fpn 全部层做多尺度自相似平均（默认开）",
    )
    feat_ms.add_argument(
        "--no-feat-multiscale",
        dest="feat_multiscale",
        action="store_false",
        help="只用最深层 vision_features 做单层自相似",
    )
    p.set_defaults(feat_multiscale=True)

    # ----- 阶段 2：CTR (sparse track) -----
    p.add_argument(
        "--no-ctr",
        action="store_true",
        help="关闭 Cross-Temporal Re-prompting 阶段（仅 V1 vis_sim + IoU 残差）",
    )
    p.add_argument(
        "--ctr-mode",
        type=str,
        default="text+box",
        choices=["text+box", "box"],
        help="CTR 反向 prompt 模式：'text+box'（默认，唯一推荐）保留 set_text_prompt 缓存的"
             " 类别文本特征 + bbox 联合 prompt；'box' 走 SAM3 'visual' 占位文本（类别无关），"
             "实测在新建建筑数据集（如 WHU-CD）会大量误删真变化导致 F1 暴跌，**仅作 ablation"
             "复现失败模式用**。",
    )
    p.add_argument(
        "--ctr-iou-thr",
        type=float,
        default=0.9,
        help="反向 prompt 召回 mask 与 candidate blob 的 IoU 阈值；≥ 此值判为伪变化（默认 0.9）",
    )
    p.add_argument(
        "--ctr-box-dilation",
        type=float,
        default=1.2,
        help="反向 prompt bbox 膨胀系数（默认 1.2x，过紧会把目标边界切掉、过松易召回临域物）",
    )
    p.add_argument(
        "--ctr-min-blob-area",
        type=int,
        default=64,
        help="只对面积 ≥ 该值的候选连通域做反向 prompt（默认 64，避免在椒盐碎渣上耗 grounding 前向）",
    )
    p.add_argument(
        "--ctr-max-blobs",
        type=int,
        default=64,
        help="单方向（appeared / disappeared）最多反向 prompt 多少个候选（按面积 top-k；0 表示不限）",
    )

    # ----- 阶段 3：IoU 残差兜底 -----
    p.add_argument(
        "--iou-match-thr",
        type=float,
        default=0.3,
        help="图斑级 IoU 阈值（默认 0.3；--no-iou-align 时忽略）",
    )
    p.add_argument(
        "--min-blob-area",
        type=int,
        default=32,
        help="连通域处理的最小面积（像素）",
    )
    p.add_argument(
        "--no-iou-align",
        action="store_true",
        help="关闭 IoU 残差阶段（final 仅由 vis_sim + CTR 决定）",
    )

    return p.parse_args()


def _spawn_workers_and_wait(gpu_ids: list[str], log_prefix: str) -> int:
    """**父进程**：按 ``gpu_ids`` 的卡数 spawn N 个 worker 子进程，自己只阻塞等待。

    每个 worker 子进程：
      - ``CUDA_VISIBLE_DEVICES=<single id>``：独占该 worker 对应的物理卡
      - 环境变量 ``_TRACE_RANK=R`` / ``_TRACE_WORLD_SIZE=N``：触发 worker 模式
        （main() 据此进入数据切片分支；``_apply_cuda_visible_from_argv`` 据此跳过 argv 解析）
      - 命令行参数 ``sys.argv`` 原封不动透传：worker 看到一模一样的 args，行为一致

    父进程**不**调用 ``build_sam3_image_model``、不分配任何 CUDA 资源，纯阻塞 ``Popen.wait()``。
    这样：
      - 父进程内存极小（只 Python + torch 框架，没有模型参数）
      - 不占用任何 GPU（避免与某个 worker 争资源）
      - 进程间零通信开销，pairs 切分是静态的（每个 worker 跑 ``pairs[rank::N]``）

    Returns:
        0 全部 worker 成功；1 任一 worker 非 0 退出
    """
    import subprocess
    import uuid
    n = len(gpu_ids)
    run_id = os.environ.get("_TRACE_RUN_ID") or uuid.uuid4().hex
    print(
        f"{log_prefix} 检测到 {n} 张可见 GPU ({','.join(gpu_ids)}) → "
        f"自动 spawn {n} 个 worker 并行（数据并行，每 worker 独占 1 卡）"
    )
    procs: list[tuple[int, str, "subprocess.Popen"]] = []
    for r, gid in enumerate(gpu_ids):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gid       # worker 只看到自己那张卡
        env["_TRACE_RANK"] = str(r)           # worker 模式开关 + rank
        env["_TRACE_WORLD_SIZE"] = str(n)
        env["_TRACE_RUN_ID"] = run_id          # one-shot APS decision namespace
        cmd = [sys.executable] + sys.argv       # 原样透传 CLI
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

    多卡数据并行（**自动**，无需新增 CLI 参数）：
      - 父进程检测 ``CUDA_VISIBLE_DEVICES`` 中的卡数 N（``0,1,2`` → N=3）
      - 若 N > 1 且批量目录模式 → 自动 ``spawn`` N 个 worker（每 worker 独占 1 卡）并阻塞等齐
      - 单对图模式或 N=1 → 退化为原单进程串行，零行为差异
      - worker 之间通过环境变量 ``_TRACE_RANK`` / ``_TRACE_WORLD_SIZE`` 协调切片
    """
    args = parse_args()

    # ----- 检测当前角色：父进程 vs worker 子进程 -----
    is_worker = "_TRACE_RANK" in os.environ
    # 仅父进程允许用 --gpu/--gpus 覆写 CUDA_VISIBLE_DEVICES；worker 已被父进程显式分卡。
    if not is_worker:
        if args.gpus is not None and str(args.gpus).strip() != "":
            os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpus).strip()
        elif args.gpu is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(int(args.gpu))

    cvd_raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpu_ids = [g.strip() for g in cvd_raw.split(",") if g.strip()]

    # 提前判定 batch_mode（spawn 决策需要它），避免父进程之后再做 model 加载等无谓工作
    pa = Path(args.img_a).expanduser().resolve()
    pb = Path(args.img_b).expanduser().resolve()
    if not pa.exists() or not pb.exists():
        raise FileNotFoundError(f"路径不存在: {pa} 或 {pb}")
    if pa.is_dir() != pb.is_dir():
        raise ValueError("-a 与 -b 必须同为目录或同为图像文件，不能混用。")
    batch_mode = pa.is_dir()

    # ----- 父进程 + 批量 + 多卡 → spawn workers, 阻塞等齐, 退出 -----
    # 父进程自身不构造 SAM3，也不分配任何 CUDA 资源（节省内存 + 避免 CUDA init 冲突）
    if not is_worker and len(gpu_ids) > 1 and batch_mode:
        rc = _spawn_workers_and_wait(gpu_ids, "[TRACE-Sparse]")
        sys.exit(rc)

    # ----- 父进程 + 单对图 + 多卡 → 警告并只用第一张卡（多卡对单对没意义）-----
    if not is_worker and len(gpu_ids) > 1 and not batch_mode:
        print(
            f"[TRACE-Sparse][WARN] CUDA_VISIBLE_DEVICES={cvd_raw} 含 {len(gpu_ids)} 张卡，"
            f"但单对图模式无法并行；只用 GPU {gpu_ids[0]}"
        )
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids[0]

    # ----- 此时要么是单进程父进程（≤1 张卡），要么是 worker 子进程 -----
    if is_worker:
        rk = int(os.environ["_TRACE_RANK"])
        ws = int(os.environ["_TRACE_WORLD_SIZE"])
        if ws < 1 or rk < 0 or rk >= ws:
            raise ValueError(f"非法 worker rank/world_size: rk={rk} ws={ws}")
    else:
        rk = 0
        ws = 1
    log_prefix = "[TRACE-Sparse]" if ws == 1 else f"[TRACE-Sparse][r{rk}/{ws}]"

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, ""):
        print(f"{log_prefix} CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")
    if str(device).startswith("cuda") and torch.cuda.is_available():
        print(f"{log_prefix} torch uses index 0 -> {torch.cuda.get_device_name(0)}")

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    prompt_b = (args.prompt_b or "").strip()
    if not prompt_b:
        raise ValueError("--prompt-b 不能为空")
    prompt_a_raw = (args.prompt_a or "").strip()
    prompt_a_eff = prompt_a_raw if prompt_a_raw else prompt_b
    prompt_a_defaulted = not bool(prompt_a_raw)

    print(f"{log_prefix} device={device}  ckpt={args.sam_ckpt}  conf={args.conf}")
    print(
        f"{log_prefix} stages: vis_sim(thr={args.feat_unchanged_thr})"
        f" -> CTR({'OFF' if args.no_ctr else f'mode={args.ctr_mode},iou>={args.ctr_iou_thr},dilate={args.ctr_box_dilation}'})"
        f" -> IoU({'OFF' if args.no_iou_align else f'thr={args.iou_match_thr}'})"
    )
    if not args.no_ctr and args.ctr_mode == "box":
        print(
            f"{log_prefix}[WARN] --ctr-mode=box 是 ablation 模式（class-agnostic），实测在 "
            "新建建筑数据集会大量误删真变化导致 F1 大跌；非论文 ablation 请用 'text+box'"
        )
    model = build_sam3_image_model(
        bpe_path=None,
        device=device,
        eval_mode=True,
        checkpoint_path=args.sam_ckpt,
        load_from_HF=False,
        enable_segmentation=True,
        enable_inst_interactivity=False,
        compile=False,
    )
    processor = Sam3Processor(model, device=device, confidence_threshold=args.conf)

    # ========== 分支 A：批量目录 ==========
    if batch_mode:
        pairs_full = _list_paired_image_paths(pa, pb)
        # 多进程数据并行：每个 rank 只处理 pairs[rank::ws] 这一片。
        # 用 stride 切（而非连续切）能让相邻 pair 落到不同 rank，每个 rank 内的工作复杂度
        # 分布更均匀（避免某 rank 全是大图 / 全是小图导致负载不平衡）。
        if ws > 1:
            pairs = pairs_full[rk::ws]
            print(
                f"{log_prefix} 批量模式: 全量 {len(pairs_full)} 对 → 本 rank 切到 {len(pairs)} 对"
                f" (stride={ws}, offset={rk}) -> {out_dir}"
            )
        else:
            pairs = pairs_full
            print(
                f"{log_prefix} 批量模式: {len(pairs)} 对；仅写入与 -a 侧同文件名的 final 掩膜 -> {out_dir}"
            )
        n_ok = 0
        n_fail = 0
        # 累积 CTR 触发统计，便于事后估「不对称失败模式占比」这种 punch line 数据
        sum_app_blobs = 0
        sum_app_fa = 0
        sum_dis_blobs = 0
        sum_dis_fa = 0
        t_batch0 = time.perf_counter()
        # 多 rank 时让每个 rank 的 tqdm 占据不同行（position=rk），且 leave=True 保留最终行；
        # 单 rank 时退化为原 desc。
        if tqdm is not None and ws == 1:
            pbar = tqdm(pairs, desc="TRACE sparse track (vis+CTR+IoU)", unit="pair", dynamic_ncols=True)
        elif tqdm is not None:
            pbar = tqdm(
                pairs,
                desc=f"sparse track r{rk}/{ws}",
                unit="pair",
                position=rk,
                leave=True,
                dynamic_ncols=True,
            )
        else:
            pbar = pairs
        for ipa, ipb in pbar:
            t0 = time.perf_counter()
            try:
                out = _forward_one_pair(processor, ipa, ipb, args, prompt_a_eff, prompt_b)
            except Exception as err:
                n_fail += 1
                msg = f"[Error] 跳过 {ipa.name}: {err}"
                if tqdm is not None:
                    tqdm.write(msg)
                else:
                    print(msg)
                done = n_ok + n_fail
                succ = (100.0 * n_ok / done) if done else 0.0
                if tqdm is not None:
                    pbar.set_postfix(
                        ok=n_ok,
                        fail=n_fail,
                        succ_pct=f"{succ:.2f}%",
                        last_s=f"{time.perf_counter() - t0:.3f}",
                        refresh=True,
                    )
                continue
            final_u8 = (out["final01"].astype(np.uint8) * 255)
            cv2.imwrite(str(out_dir / ipa.name), final_u8)
            sum_app_blobs += int(out["n_appeared_blobs"])
            sum_app_fa += int(out["n_appeared_fa_blobs"])
            sum_dis_blobs += int(out["n_disappeared_blobs"])
            sum_dis_fa += int(out["n_disappeared_fa_blobs"])
            n_ok += 1
            dt = time.perf_counter() - t0
            chg_ratio = float(np.mean(out["final01"]))
            done = n_ok + n_fail
            succ = (100.0 * n_ok / done) if done else 0.0
            if tqdm is not None:
                pbar.set_postfix(
                    ok=n_ok,
                    fail=n_fail,
                    succ_pct=f"{succ:.2f}%",
                    last_s=f"{dt:.3f}",
                    chg=f"{chg_ratio:.4f}",
                    ctr_fa=f"{sum_app_fa + sum_dis_fa}/{sum_app_blobs + sum_dis_blobs}",
                    refresh=True,
                )
        total_s = time.perf_counter() - t_batch0
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        n_pairs_local = len(pairs)
        n_pairs_global = len(pairs_full)
        succ_pair_pct = 100.0 * n_ok / max(1, n_pairs_local)
        ctr_total_blobs = sum_app_blobs + sum_dis_blobs
        ctr_total_fa = sum_app_fa + sum_dis_fa
        ctr_fa_rate = (100.0 * ctr_total_fa / ctr_total_blobs) if ctr_total_blobs else 0.0
        # 多进程时每个 rank 各自落 batch_run_config.rank{r}of{N}.txt 避免互相覆盖；
        # 单进程仍写 batch_run_config.txt 与历史一致
        config_name = (
            "batch_run_config.txt" if ws == 1 else f"batch_run_config.rank{rk}of{ws}.txt"
        )
        (out_dir / config_name).write_text(
            f"mode=batch (sparse track: vis_sim + CTR re-prompt + IoU residual)\n"
            f"world_size={ws}  rank={rk}  shard_stride={ws}  shard_offset={rk}\n"
            f"dir_a={str(pa)!r}\n"
            f"dir_b={str(pb)!r}\n"
            f"n_pairs_global={n_pairs_global}  n_pairs_this_rank={n_pairs_local}  "
            f"n_written={n_ok}  n_fail={n_fail}\n"
            f"success_pct_of_pairs_this_rank={succ_pair_pct:.4f}\n"
            f"total_sec_this_rank={total_s:.6f}\n"
            f"mean_sec_per_pair_this_rank={total_s / max(1, n_pairs_local):.6f}\n"
            f"prompt_a_effective={prompt_a_eff!r}\n"
            f"prompt_b={prompt_b!r}\n"
            f"prompt_a_defaulted_to_b={prompt_a_defaulted}\n"
            f"device={device}\n"
            f"CUDA_VISIBLE_DEVICES={vis!r}\n"
            f"conf={args.conf}\n"
            f"only_best={args.only_best}\n"
            f"feat_multiscale={bool(args.feat_multiscale)}  "
            f"feat_unchanged_thr={args.feat_unchanged_thr}\n"
            f"no_ctr={args.no_ctr}  ctr_mode={args.ctr_mode!r}  ctr_iou_thr={args.ctr_iou_thr}  "
            f"ctr_box_dilation={args.ctr_box_dilation}  "
            f"ctr_min_blob_area={args.ctr_min_blob_area}  ctr_max_blobs={args.ctr_max_blobs}\n"
            f"iou_match_thr={args.iou_match_thr}  min_blob_area={args.min_blob_area}  "
            f"no_iou_align={args.no_iou_align}\n"
            f"--- CTR 触发统计（仅本 rank）---\n"
            f"appeared_blobs_total={sum_app_blobs}  appeared_false_alarms={sum_app_fa}\n"
            f"disappeared_blobs_total={sum_dis_blobs}  disappeared_false_alarms={sum_dis_fa}\n"
            f"ctr_overall_false_alarm_rate_pct={ctr_fa_rate:.4f}  "
            f"(总反向 prompt 验证数 {ctr_total_blobs}，被判伪变化 {ctr_total_fa})\n",
            encoding="utf-8",
        )
        print(
            f"{log_prefix} 批量完成: 本 rank 成功 {n_ok}/{n_pairs_local} (全量 {n_pairs_global})  "
            f"失败 {n_fail}  成功率 {succ_pair_pct:.2f}%  总耗时 {total_s:.3f}s  "
            f"均对 {total_s / max(1, n_pairs_local):.3f}s/对"
        )
        print(
            f"{log_prefix} CTR 统计: appeared {sum_app_fa}/{sum_app_blobs} 伪变化  "
            f"disappeared {sum_dis_fa}/{sum_dis_blobs} 伪变化  "
            f"整体 FA 率 {ctr_fa_rate:.2f}%  -> {out_dir}"
        )
        return

    # ========== 分支 B：单对图像 ==========
    if pa.resolve() == pb.resolve():
        print("[Warn] -a 与 -b 指向同一文件路径，T1/T2 输入相同，特征会几乎一致。")

    out = _forward_one_pair(processor, pa, pb, args, prompt_a_eff, prompt_b)
    mask_a = out["mask_a"]
    mask_b = out["mask_b"]
    h0 = int(out["h0"])
    pil_b = out["pil_b"]
    overlap_ab = out["overlap_ab"]
    change_xor = out["change_xor"]
    unchanged_conf = out["unchanged_conf"]
    vis_sim = out["vis_sim"]
    feat_kept = out["feat_kept"]
    feat_removed = out["feat_removed"]
    ctr_appeared_fa = out["ctr_appeared_fa"]
    ctr_disappeared_fa = out["ctr_disappeared_fa"]
    ctr_false_alarm = out["ctr_false_alarm"]
    ctr_retrieved_t1 = out["ctr_retrieved_t1"]
    ctr_retrieved_t2 = out["ctr_retrieved_t2"]
    ctr_kept = out["ctr_kept"]
    ctr_removed = out["ctr_removed"]
    ctr_records_a2t1 = out["ctr_records_a2t1"]
    ctr_records_b2t2 = out["ctr_records_b2t2"]
    matched_same = out["matched_same"]
    final01 = out["final01"]
    a_not_b_f = out["a_not_b_f"]
    b_not_a_f = out["b_not_a_f"]
    na = int(out["na"])
    nb = int(out["nb"])
    n_iou_pairs = int(out["n_iou_pairs"])
    n_app_blobs = int(out["n_appeared_blobs"])
    n_dis_blobs = int(out["n_disappeared_blobs"])
    n_app_fa = int(out["n_appeared_fa_blobs"])
    n_dis_fa = int(out["n_disappeared_fa_blobs"])

    img_b_bgr = cv2.cvtColor(np.asarray(pil_b), cv2.COLOR_RGB2BGR)
    img_a_bgr = cv2.cvtColor(np.asarray(out["pil_a"]), cv2.COLOR_RGB2BGR)

    # --- 二值/灰度中间结果 ---
    cv2.imwrite(str(out_dir / "mask_T1.png"), (mask_a * 255).astype(np.uint8))
    cv2.imwrite(str(out_dir / "mask_T2.png"), (mask_b * 255).astype(np.uint8))
    cv2.imwrite(str(out_dir / "overlap_AB.png"), (overlap_ab * 255).astype(np.uint8))
    cv2.imwrite(str(out_dir / "change_xor.png"), (change_xor * 255).astype(np.uint8))
    cv2.imwrite(
        str(out_dir / "vis_self_sim.png"),
        np.clip(vis_sim * 255.0, 0, 255).astype(np.uint8),
    )
    cv2.imwrite(
        str(out_dir / "unchanged_conf.png"),
        np.clip(unchanged_conf * 255.0, 0, 255).astype(np.uint8),
    )
    cv2.imwrite(
        str(out_dir / "stage1_vis_kept.png"), (feat_kept * 255).astype(np.uint8)
    )
    cv2.imwrite(
        str(out_dir / "stage1_vis_removed.png"), (feat_removed * 255).astype(np.uint8)
    )

    # --- CTR 中间结果 ---
    cv2.imwrite(str(out_dir / "stage2_ctr_appeared_falsealarm.png"),
                (ctr_appeared_fa * 255).astype(np.uint8))
    cv2.imwrite(str(out_dir / "stage2_ctr_disappeared_falsealarm.png"),
                (ctr_disappeared_fa * 255).astype(np.uint8))
    cv2.imwrite(str(out_dir / "stage2_ctr_falsealarm_total.png"),
                (ctr_false_alarm * 255).astype(np.uint8))
    cv2.imwrite(str(out_dir / "stage2_ctr_retrieved_in_T1.png"),
                (ctr_retrieved_t1 * 255).astype(np.uint8))
    cv2.imwrite(str(out_dir / "stage2_ctr_retrieved_in_T2.png"),
                (ctr_retrieved_t2 * 255).astype(np.uint8))
    cv2.imwrite(str(out_dir / "stage2_ctr_kept.png"), (ctr_kept * 255).astype(np.uint8))
    cv2.imwrite(str(out_dir / "stage2_ctr_removed.png"), (ctr_removed * 255).astype(np.uint8))

    # --- CTR 验证可视化：在 T1 / T2 上画候选 bbox + 召回结果 ---
    # 红色 = 候选 bbox（appeared blob 在 T2 取，去 T1 验证；disappeared 反之）
    # 绿色 = 该候选被 SAM3 box-only 反向召回 → 判伪变化
    # 蓝色 = 该候选反向召回失败 → 真变化
    vis_ctr_t1 = img_a_bgr.copy()
    for r in ctr_records_a2t1:
        x0, y0, x1, y1 = r["bbox"]
        color = (0, 255, 0) if r.get("verified_false_alarm") else (255, 0, 0)
        cv2.rectangle(vis_ctr_t1, (x0, y0), (x1, y1), color, 2)
        tag = f"iou={r['best_iou']:.2f}"
        cv2.putText(vis_ctr_t1, tag, (x0, max(0, y0 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    cv2.imwrite(str(out_dir / "stage2_ctr_verify_on_T1.jpg"), vis_ctr_t1)

    vis_ctr_t2 = img_b_bgr.copy()
    for r in ctr_records_b2t2:
        x0, y0, x1, y1 = r["bbox"]
        color = (0, 255, 0) if r.get("verified_false_alarm") else (255, 0, 0)
        cv2.rectangle(vis_ctr_t2, (x0, y0), (x1, y1), color, 2)
        tag = f"iou={r['best_iou']:.2f}"
        cv2.putText(vis_ctr_t2, tag, (x0, max(0, y0 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    cv2.imwrite(str(out_dir / "stage2_ctr_verify_on_T2.jpg"), vis_ctr_t2)

    # --- 最终结果 ---
    cv2.imwrite(str(out_dir / "matched_same_object_iou.png"), (matched_same * 255).astype(np.uint8))
    cv2.imwrite(str(out_dir / "final_mask.png"), (final01 * 255).astype(np.uint8))

    # --- 在 T2 底图上叠 T2-only 蓝、T1-only 红 ---
    dual = img_b_bgr.astype(np.float32)
    dual = dual * (1.0 - 0.4 * b_not_a_f[..., None]) + np.array([0, 0, 255], dtype=np.float32) * (
        0.4 * b_not_a_f[..., None]
    )
    dual = dual * (1.0 - 0.4 * a_not_b_f[..., None]) + np.array([255, 0, 0], dtype=np.float32) * (
        0.4 * a_not_b_f[..., None]
    )
    dual = np.clip(dual, 0, 255).astype(np.uint8)
    line1 = f"T1: {prompt_a_eff[:40]}" + (" (=B)" if prompt_a_defaulted else "")
    cv2.putText(dual, line1, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(
        dual, f"T2: {prompt_b[:40]}", (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA
    )
    ctr_tag = "OFF" if args.no_ctr else f"CTR(iou>={args.ctr_iou_thr},dil={args.ctr_box_dilation})"
    cv2.putText(
        dual,
        f"sparse track vis_sim>={args.feat_unchanged_thr:.2f} | {ctr_tag} | iou={args.iou_match_thr:.2f}",
        (8, h0 - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(out_dir / "overlay_on_T2.jpg"), dual)

    # --- JET 伪彩 unchanged_conf 叠在 T2 上 ---
    heat = cv2.applyColorMap(
        np.clip(unchanged_conf * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET
    )
    blend = cv2.addWeighted(img_b_bgr, 0.5, heat, 0.5, 0)
    cv2.imwrite(str(out_dir / "unchanged_conf_heatmap_on_T2.jpg"), blend)

    # --- 配置 + 各阶段统计快照（论文复现实验 / 诊断用）---
    vis_env = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    ctr_total_blobs = n_app_blobs + n_dis_blobs
    ctr_total_fa = n_app_fa + n_dis_fa
    ctr_fa_rate = (100.0 * ctr_total_fa / ctr_total_blobs) if ctr_total_blobs else 0.0
    (out_dir / "run_config.txt").write_text(
        f"mode=single (sparse track: vis_sim + CTR re-prompt + IoU residual)\n"
        f"prompt_a_effective={prompt_a_eff!r}\n"
        f"prompt_b={prompt_b!r}\n"
        f"prompt_a_defaulted_to_b={prompt_a_defaulted}\n"
        f"device={device}  CUDA_VISIBLE_DEVICES={vis_env!r}\n"
        f"conf={args.conf}  only_best={args.only_best}\n"
        f"instances_T1={na}  instances_T2={nb}\n"
        f"--- 阶段 1 vis_sim ---\n"
        f"feat_multiscale={bool(args.feat_multiscale)}  feat_unchanged_thr={args.feat_unchanged_thr}\n"
        f"--- 阶段 2 CTR ---\n"
        f"no_ctr={args.no_ctr}  ctr_mode={args.ctr_mode!r}  ctr_iou_thr={args.ctr_iou_thr}  "
        f"ctr_box_dilation={args.ctr_box_dilation}\n"
        f"ctr_min_blob_area={args.ctr_min_blob_area}  ctr_max_blobs={args.ctr_max_blobs}\n"
        f"appeared candidates probed={n_app_blobs}  verified false alarms={n_app_fa}\n"
        f"disappeared candidates probed={n_dis_blobs}  verified false alarms={n_dis_fa}\n"
        f"CTR overall false-alarm rate={ctr_fa_rate:.2f}%  "
        f"(total {ctr_total_fa}/{ctr_total_blobs})\n"
        f"--- 阶段 3 IoU residual ---\n"
        f"iou_match_thr={args.iou_match_thr}  min_blob_area={args.min_blob_area}  "
        f"no_iou_align={args.no_iou_align}  matched_pairs={n_iou_pairs}\n"
        f"--- 输出说明 ---\n"
        f"mask_T1.png / mask_T2.png : SAM3 文本分支原始分割并集\n"
        f"vis_self_sim.png / unchanged_conf.png : 多尺度视觉自相似（V1）\n"
        f"stage1_vis_*.png : vis_sim 连通域剔除前后\n"
        f"stage2_ctr_appeared/disappeared_falsealarm.png : CTR 各方向被判伪变化的整块\n"
        f"stage2_ctr_retrieved_in_T1/T2.png : 反向 box prompt 实际从 SAM3 召回的 mask 并集\n"
        f"stage2_ctr_verify_on_T1/T2.jpg : 候选 bbox 可视化（绿=被验证为伪变化, 红=保留为真变化）\n"
        f"stage2_ctr_kept/removed.png : CTR 后剩余 / 被剔除候选\n"
        f"matched_same_object_iou.png : 阶段 3 图斑级 IoU 匹配并集\n"
        f"final_mask.png : 三层串联后的最终变化掩膜\n"
        f"overlay_on_T2.jpg : T2 底图上叠 T2-only(蓝) / T1-only(红)\n",
        encoding="utf-8",
    )
    if prompt_a_defaulted:
        print("[TRACE-Sparse] 未提供 --prompt-a，T1 与 T2 均使用 --prompt-b")
    print(f"[TRACE-Sparse] T1 instances={na}  T2 instances={nb}")
    ms_tag = "multiscale" if bool(args.feat_multiscale) else "single"
    print(
        f"[TRACE-Sparse] stage1 vis_sim ({ms_tag})  thr={args.feat_unchanged_thr}  "
        f"dropped {int(feat_removed.sum())}px"
    )
    if not args.no_ctr:
        print(
            f"[TRACE-Sparse] stage2 CTR(mode={args.ctr_mode}): appeared {n_app_fa}/{n_app_blobs} false alarm  "
            f"disappeared {n_dis_fa}/{n_dis_blobs} false alarm  "
            f"FA rate {ctr_fa_rate:.2f}%  iou>={args.ctr_iou_thr}  dilate={args.ctr_box_dilation}"
        )
    else:
        print("[TRACE-Sparse] stage2 CTR: OFF (--no-ctr)")
    if not args.no_iou_align:
        print(
            f"[TRACE-Sparse] stage3 IoU residual: pairs={n_iou_pairs}  thr={args.iou_match_thr}  "
            f"min_area={args.min_blob_area}"
        )
    else:
        print("[TRACE-Sparse] stage3 IoU residual: OFF (--no-iou-align)")
    print(f"[TRACE-Sparse] Done -> {out_dir}")


if __name__ == "__main__":
    main()
