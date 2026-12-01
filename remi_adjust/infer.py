"""Apply a predicted edit while copying all protected Gaussians verbatim."""

import numpy as np
import torch

from .data import MAX_SPLATS, WIDTHS, eligible, prepare, validate
from .model import DELETE, UPDATE, Editor, collate


def load_model(path, device):
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("schema") != 1:
        raise ValueError("Unsupported editor checkpoint")
    model = Editor(payload["size"], payload["width"], payload.get("prior")).to(device)
    model.load_state_dict(payload["state_dict"])
    return model.eval()


def apply_prediction(source, camera, patch, mask, example, out, *, threshold=.65, max_new=512):
    if not 0 < threshold <= 1 or max_new < 0:
        raise ValueError("Expected a threshold in (0,1] and a nonnegative birth budget")
    mask = mask.astype(bool)
    ids = example["ids"]
    n = len(ids)
    logits = out["action"][0, :n].softmax(-1).cpu().numpy()
    choice = logits.argmax(axis=-1)
    ok = example["p_allowed"] & (logits.max(axis=-1) >= threshold)
    remove = ids[ok & (choice == DELETE)]
    # Reject moves outside the allowed patch or edit mask, rather than clipping geometry.
    moved = out["update"][0, :n].cpu().numpy()
    update = ok & (choice == UPDATE) & eligible(moved[:, :3], patch, camera, mask)
    updated = ids[update]
    new_rows = out["new"][0].cpu().numpy()
    prob = out["birth"][0].sigmoid().cpu().numpy()
    candidates = np.flatnonzero(example["g_allowed"] & (prob >= threshold)
                                & eligible(new_rows[:, :3], patch, camera, mask))
    max_new = min(max_new, MAX_SPLATS - len(source["positions"]) + len(remove))
    born = candidates[np.argsort(-prob[candidates], kind="stable")[:max_new]]
    if len(remove) == len(source["positions"]) and not len(born):
        raise ValueError("The edit would remove the entire asset; lower the scope or raise the threshold")
    keep = np.ones(len(source["positions"]), dtype=bool)
    keep[remove] = False
    modified, added = patch.unpack(moved[update], camera), patch.unpack(new_rows[born], camera)
    result = {}
    for key in WIDTHS:
        rows = source[key].copy()
        rows[updated] = modified[key]
        result[key] = np.concatenate((rows[keep], added[key].astype(np.float32)))
    report = {"updated_ids": updated.tolist(), "deleted_ids": remove.tolist(), "new_cells": born.tolist()}
    return validate(result), report


@torch.inference_mode()
def edit(model, source, camera, patch, before, edited, mask, *, encoder=None, **options):
    example = prepare(source, camera, patch, before, edited, mask, model.size)
    mask = mask.astype(bool)
    if not np.any(mask) or np.array_equal(before[mask], edited[mask]):
        return {key: value.copy() for key, value in source.items()}, {
            "updated_ids": [], "deleted_ids": [], "new_cells": []}
    if model.prior_tag:
        if encoder is None or encoder.tag != model.prior_tag:
            raise ValueError("This checkpoint requires its matching frozen DINO encoder")
        example["image_prior"] = encoder(before, edited, mask)
    batch = collate([example], model.grid.device)
    return apply_prediction(source, camera, patch, mask, example, model(batch), **options)
