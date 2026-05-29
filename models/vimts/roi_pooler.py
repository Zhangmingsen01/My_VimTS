import math
from typing import List

import torch
from torch import nn
from torchvision.ops import roi_align


class Boxes:
    def __init__(self, tensor: torch.Tensor):
        if tensor.ndim != 2 or tensor.shape[-1] != 4:
            raise ValueError("Boxes expects a tensor of shape (N, 4)")
        self.tensor = tensor

    def area(self) -> torch.Tensor:
        boxes = self.tensor
        return (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (
            boxes[:, 3] - boxes[:, 1]
        ).clamp(min=0)


def _cat(tensors: List[torch.Tensor], dim: int = 0) -> torch.Tensor:
    if len(tensors) == 1:
        return tensors[0]
    return torch.cat(tensors, dim=dim)


def _convert_boxes_to_pooler_format(box_lists: List[Boxes]) -> torch.Tensor:
    pooler_fmt_boxes = []
    for batch_index, box_list in enumerate(box_lists):
        box_tensor = box_list.tensor
        repeated_index = torch.full_like(
            box_tensor[:, :1],
            batch_index,
            dtype=box_tensor.dtype,
            device=box_tensor.device,
        )
        pooler_fmt_boxes.append(torch.cat((repeated_index, box_tensor), dim=1))
    return _cat(pooler_fmt_boxes, dim=0)


def _assign_boxes_to_levels(
    box_lists: List[Boxes],
    min_level: int,
    max_level: int,
    canonical_box_size: int,
    canonical_level: int,
) -> torch.Tensor:
    box_sizes = torch.sqrt(_cat([boxes.area() for boxes in box_lists]))
    level_assignments = torch.floor(
        canonical_level + torch.log2(box_sizes / canonical_box_size + 1e-8)
    )
    level_assignments = torch.clamp(level_assignments, min=min_level, max=max_level)
    return level_assignments.to(torch.int64) - min_level


class _ROIAlign(nn.Module):
    def __init__(self, output_size, spatial_scale, sampling_ratio, aligned):
        super().__init__()
        self.output_size = output_size
        self.spatial_scale = spatial_scale
        self.sampling_ratio = sampling_ratio
        self.aligned = aligned

    def forward(self, x: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        return roi_align(
            x,
            boxes,
            self.output_size,
            spatial_scale=self.spatial_scale,
            sampling_ratio=self.sampling_ratio,
            aligned=self.aligned,
        )


class ROIPooler(nn.Module):
    def __init__(
        self,
        output_size,
        scales,
        sampling_ratio,
        pooler_type,
        canonical_box_size=224,
        canonical_level=4,
    ):
        super().__init__()
        if isinstance(output_size, int):
            output_size = (output_size, output_size)
        if pooler_type == "ROIAlign":
            aligned = False
        elif pooler_type == "ROIAlignV2":
            aligned = True
        else:
            raise ValueError(f"Unsupported pooler type for VimTS: {pooler_type}")

        self.output_size = output_size
        self.level_poolers = nn.ModuleList(
            _ROIAlign(output_size, scale, sampling_ratio, aligned) for scale in scales
        )

        min_level = -math.log2(scales[0])
        max_level = -math.log2(scales[-1])
        if not (math.isclose(min_level, int(min_level)) and math.isclose(max_level, int(max_level))):
            raise ValueError("Feature map strides must be powers of 2")
        self.min_level = int(min_level)
        self.max_level = int(max_level)
        if len(scales) != self.max_level - self.min_level + 1:
            raise ValueError("Feature map scales must form a contiguous pyramid")
        self.canonical_level = canonical_level
        self.canonical_box_size = canonical_box_size

    def forward(self, x: List[torch.Tensor], box_lists: List[Boxes]) -> torch.Tensor:
        if not isinstance(x, list) or not isinstance(box_lists, list):
            raise TypeError("ROIPooler expects list inputs")
        if len(x) != len(self.level_poolers):
            raise ValueError(f"Expected {len(self.level_poolers)} feature levels, got {len(x)}")
        if len(box_lists) != x[0].shape[0]:
            raise ValueError("Number of box lists must match the batch size")
        if len(box_lists) == 0:
            return torch.zeros(
                (0, x[0].shape[1]) + self.output_size,
                device=x[0].device,
                dtype=x[0].dtype,
            )

        pooler_fmt_boxes = _convert_boxes_to_pooler_format(box_lists)
        if pooler_fmt_boxes.numel() == 0:
            return torch.zeros(
                (0, x[0].shape[1]) + self.output_size,
                device=x[0].device,
                dtype=x[0].dtype,
            )

        if len(self.level_poolers) == 1:
            return self.level_poolers[0](x[0], pooler_fmt_boxes)

        level_assignments = _assign_boxes_to_levels(
            box_lists,
            self.min_level,
            self.max_level,
            self.canonical_box_size,
            self.canonical_level,
        )
        output = torch.zeros(
            (pooler_fmt_boxes.shape[0], x[0].shape[1]) + self.output_size,
            dtype=x[0].dtype,
            device=x[0].device,
        )
        for level, pooler in enumerate(self.level_poolers):
            inds = torch.nonzero(level_assignments == level, as_tuple=True)[0]
            if inds.numel() == 0:
                continue
            output.index_put_((inds,), pooler(x[level], pooler_fmt_boxes[inds]))
        return output
