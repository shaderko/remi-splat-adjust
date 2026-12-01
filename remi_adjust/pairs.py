"""Supervision for real or synthetic pairs with explicit Gaussian edit labels."""

import json
from pathlib import Path

import numpy as np

from .data import (
    PARAMS,
    cell_ids,
    eligible,
    load_archive,
    load_mask,
    load_rgb,
    prepare,
    read_view,
)
from .model import DELETE, UPDATE


def labeled(source, target, camera, patch, before, guide, mask, size, updated, deleted, births):
    """updated = (source ID, target ID) pairs; deleted/births are row indices."""
    example = prepare(source, camera, patch, before, guide, mask, size)
    ids = example["ids"]
    src_update, target_update = np.asarray(updated, dtype=np.int64).reshape(-1, 2).T
    deleted, births = np.asarray(deleted, dtype=np.int64), np.asarray(births, dtype=np.int64)
    src_edited = np.r_[src_update, deleted]
    dst_edited = np.r_[target_update, births]
    for edit, bound in [(src_edited, len(source["positions"])), (dst_edited, len(target["positions"]))]:
        if len(edit) != len(np.unique(edit)) or np.any((edit < 0) | (edit >= bound)):
            raise ValueError("Each labeled Gaussian ID must be unique and in range")
    lookup = np.full(len(source["positions"]), -1, dtype=np.int64)
    lookup[ids] = np.arange(len(ids))
    local_edit = lookup[src_edited]
    if np.any(local_edit < 0) or not example["p_allowed"][local_edit].all():
        raise ValueError("A source edit label is outside the patch or mask")
    packed = patch.pack(target, camera, dst_edited)
    if not eligible(packed[:, :3], patch, camera, mask).all():
        raise ValueError("An update destination or birth is outside the patch or mask")
    new_rows = packed[len(target_update):]
    cells = cell_ids(new_rows[:, :3], size)
    if len(cells) != len(np.unique(cells)):
        raise ValueError("More than one birth occupies a cell; split the patch or increase --grid")
    if not example["g_allowed"][cells].all():
        raise ValueError("A birth cell center is outside the edit mask; widen the mask slightly")
    action = np.zeros(len(ids), dtype=np.int64)
    rows = example["points"].copy()
    action[lookup[src_update]] = UPDATE
    action[lookup[deleted]] = DELETE
    rows[lookup[src_update]] = packed[:len(target_update)]
    birth = np.zeros(size**3, dtype=bool)
    birth[cells] = True
    new = np.zeros((size**3, PARAMS), dtype=np.float32)
    new[cells] = new_rows
    return dict(example, action=action, update=rows, birth=birth, new=new)


def read_pairs(path, size, encoder=None):
    path = Path(path).resolve()
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON list of labeled pairs")
    for i, row in enumerate(rows):
        try:
            files = {key: path.parent / row[key] for key in ("view", "before", "guide", "mask", "source", "target")}
            camera, patch = read_view(files["view"])
            before, guide, mask = load_rgb(files["before"]), load_rgb(files["guide"]), load_mask(files["mask"])
            entry = labeled(load_archive(files["source"]), load_archive(files["target"]), camera, patch,
                            before, guide, mask, size, row["updated"], row["deleted"], row["births"])
            if encoder is not None:
                entry["image_prior"] = encoder(before, guide, mask)
            yield entry
        except (OSError, ValueError, KeyError) as err:
            raise ValueError(f"Invalid pair at index {i} in {path}: {err}") from err
