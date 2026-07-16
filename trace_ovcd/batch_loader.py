#!/usr/bin/env python3
"""Optional batched image-pair loader for TRACE inference."""
from __future__ import annotations

from pathlib import Path


from . import dense_response  # noqa: E402

torch = dense_response.torch
from torch.utils.data import Dataset  # noqa: E402
from torchvision.transforms import v2 as _tv2  # noqa: E402


class PairDataset(Dataset):
    """每个样本 = 一对 (T1, T2):读图 + 对齐 + transform,全在 CPU worker 完成。"""

    def __init__(self, pairs: list[tuple[Path, Path]], transform):
        self.pairs = pairs
        self.transform = transform

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int) -> dict:
        pa, pb = self.pairs[i]
        pil_a, pil_b, h0, w0 = dense_response._load_pair_pils(pa, pb)
        ta = self.transform(_tv2.functional.to_image(pil_a))
        tb = self.transform(_tv2.functional.to_image(pil_b))
        return {"ta": ta, "tb": tb, "h0": h0, "w0": w0, "name": pa.name}


def collate_pairs(items: list[dict]) -> tuple["torch.Tensor", list[dict]]:
    """(B 对) → imgs (2B,3,H,W) 按 [a1,b1,a2,b2,...] 排布 + 逐对 meta。"""
    imgs = torch.stack([t for it in items for t in (it["ta"], it["tb"])], dim=0)
    metas = [{"h0": it["h0"], "w0": it["w0"], "name": it["name"]} for it in items]
    return imgs, metas


def _slice_any(x, idx: int, batch: int):
    """递归把 backbone_out 里 batch 维 == batch 的张量切出第 idx 张(视图,零拷贝)。"""
    if torch.is_tensor(x):
        return x[idx:idx + 1] if (x.dim() >= 1 and int(x.shape[0]) == batch) else x
    if isinstance(x, dict):
        return {k: _slice_any(v, idx, batch) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        out = [_slice_any(v, idx, batch) for v in x]
        return tuple(out) if isinstance(x, tuple) else out
    return x


@torch.inference_mode()
def backbone_states_for_pairs(
    model, imgs_gpu: "torch.Tensor", metas: list[dict]
) -> list[tuple[dict, dict]]:
    """一批 2B 图一次过 backbone → 每对切回 (state_a, state_b)。

    state 布局与 ``Sam3Processor.set_image`` 产物一致(original_height/width +
    backbone_out),可直接喂 ``set_text_prompt`` / 响应场 / CTR。
    (本工程 enable_inst_interactivity=False,无须 set_image 里的 sam2 conv 修饰。)
    """
    bo = model.backbone.forward_image(imgs_gpu)
    B = int(imgs_gpu.shape[0])
    out: list[tuple[dict, dict]] = []
    for j, m in enumerate(metas):
        sa = {"original_height": int(m["h0"]), "original_width": int(m["w0"]),
              "backbone_out": _slice_any(bo, 2 * j, B)}
        sb = {"original_height": int(m["h0"]), "original_width": int(m["w0"]),
              "backbone_out": _slice_any(bo, 2 * j + 1, B)}
        out.append((sa, sb))
    return out
