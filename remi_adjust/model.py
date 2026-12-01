"""A compact, feed-forward conditional generator of local Gaussian edits."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import PARAMS, lattice
from .prior import DINO_CHANNELS

KEEP, UPDATE, DELETE = range(3)


def collate(examples, device):
    n = max(1, max(len(x["points"]) for x in examples))
    point_keys = {"points", "p_cells", "p_uv", "p_allowed", "action", "update"}
    keys = point_keys | {"image", "g_uv", "g_allowed", "birth", "new", "image_prior"}
    batch = {}
    for key in examples[0].keys() & keys:
        value = examples[0][key]
        if key in point_keys:
            data = np.zeros((len(examples), n, *value.shape[1:]), dtype=value.dtype)
            for i, example in enumerate(examples):
                data[i, :len(example[key])] = example[key]
        else:
            data = np.stack([e[key] for e in examples])
        batch[key] = torch.from_numpy(data).to(device)
    batch["valid"] = torch.as_tensor(np.arange(n)[None] < np.array(
        [len(e["points"]) for e in examples])[:, None], device=device)
    return batch


class Editor(nn.Module):
    def __init__(self, size=12, width=24, prior_tag=None):
        super().__init__()
        if not 4 <= size <= 32 or size % 2 or not 8 <= width <= 128:
            raise ValueError("Use an even grid size in [4, 32] and width in [8, 128]")
        self.size, self.width, self.prior_tag = size, width, prior_tag
        self.prior_proj = nn.Conv2d(DINO_CHANNELS, 24, 1) if prior_tag else None
        self.prior_mix = nn.Conv2d(72, 16, 1) if prior_tag else None
        if self.prior_mix is not None:
            nn.init.zeros_(self.prior_mix.weight)
            nn.init.zeros_(self.prior_mix.bias)
        self.register_buffer("grid", torch.from_numpy(lattice(size)), persistent=False)
        self.image = nn.Sequential(nn.Conv2d(10, 16, 3, padding=1), nn.SiLU(),
                                   nn.Conv2d(16, 16, 3, padding=1), nn.SiLU())
        self.point = nn.Sequential(nn.Linear(PARAMS, 20), nn.SiLU(), nn.Linear(20, 12))
        self.fuse = nn.Sequential(nn.Conv3d(42, width, 3, padding=1), nn.SiLU(),
                                  nn.Conv3d(width, width, 3, padding=1), nn.SiLU())
        self.context = nn.Sequential(nn.AvgPool3d(2), nn.Conv3d(width, width, 3, padding=1),
                                     nn.SiLU(), nn.Conv3d(width, width, 3, padding=1), nn.SiLU())
        self.mix = nn.Sequential(nn.Conv3d(width * 2, width, 3, padding=1), nn.SiLU())
        self.birth = nn.Conv3d(width, 1 + PARAMS, 1)
        self.action = nn.Sequential(nn.Linear(width + PARAMS + 26, width * 2), nn.SiLU(),
                                    nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, 3 + PARAMS))
        with torch.no_grad():
            self.birth.bias[0] = -3
            self.action[-1].bias[:3] = torch.tensor([2., 0., 0.])

    @staticmethod
    def sample_img(image, uv):
        return F.grid_sample(image, uv[:, None], align_corners=False)[:, :, 0].transpose(1, 2)

    @staticmethod
    def rotation(raw):
        # Normalized quaternion with the identity as a fallback at the singularity.
        identity = torch.zeros_like(raw)
        identity[..., 0] = 1
        q = torch.where(raw.norm(dim=-1, keepdim=True) > 1e-6, raw, identity)
        return F.normalize(q, dim=-1)

    def forward(self, b):
        points = b["points"]
        image = b["image"]
        image = torch.cat((image, image[:, 3:6] - image[:, :3]), dim=1)
        visual = self.image(image)
        if self.prior_proj is not None:
            prior = b["image_prior"].to(image.dtype)
            encoded = self.prior_proj(prior.flatten(0, 1)).reshape(len(points), 2, 24, *prior.shape[-2:])
            before, after = encoded.unbind(dim=1)
            semantic = self.prior_mix(torch.cat((before, after, after - before), dim=1))
            visual = visual + F.interpolate(semantic, image.shape[-2:], mode="bilinear", align_corners=False)
        image = torch.cat((image, visual), dim=1)

        # Scatter a learned summary into each occupied cell; preserve per-point features for updates.
        features = self.point(points)
        count = b["valid"].to(features.dtype)[..., None]
        n = len(self.grid)
        pooled = features.new_zeros((len(points), n, 13)).scatter_add(
            1, b["p_cells"][..., None].expand(-1, -1, 13), torch.cat((features * count, count), dim=-1))
        pooled = torch.cat((pooled[..., :12] / pooled[..., 12:].clamp_min(1), pooled[..., 12:].log1p()), -1)
        grid = self.grid.expand(len(points), -1, -1)
        visual = self.sample_img(image, b["g_uv"])
        volume = torch.cat((grid, visual, pooled), dim=-1).transpose(1, 2)
        volume = self.fuse(volume.reshape(len(points), -1, *([self.size] * 3)))
        context = F.interpolate(self.context(volume), scale_factor=2, mode="trilinear", align_corners=False)
        volume = self.mix(torch.cat((volume, context), dim=1))

        birth = self.birth(volume).flatten(2).transpose(1, 2)
        new = birth[..., 1:]
        iq = torch.zeros_like(new[..., 6:10])
        iq[..., 0] = 1
        new = torch.cat((grid + new[..., :3].tanh() / self.size,
                         new[..., 3:6].tanh() * 3 - 3.5,
                         self.rotation(iq + new[..., 6:10]),
                         new[..., 10:14].sigmoid()), dim=-1)
        local = F.grid_sample(volume, points[:, None, None, :, :3], align_corners=False)
        local = local[:, :, 0, 0].transpose(1, 2)
        pred = self.action(torch.cat((local, points, self.sample_img(image, b["p_uv"])), dim=-1))
        delta = pred[..., 3:]
        update = torch.cat((points[..., :3] + delta[..., :3].tanh() * .5,
                            points[..., 3:6] + delta[..., 3:6].tanh() * 1.4,
                            self.rotation(points[..., 6:10] + delta[..., 6:10]),
                            (points[..., 10:11] + delta[..., 10:11].tanh()).clamp(0, 1),
                            points[..., 11:14] + delta[..., 11:14].tanh()), dim=-1)
        return {"action": pred[..., :3], "update": update, "birth": birth[..., 0], "new": new}


def weights_mean(values, weights):
    return (values * weights).sum() / weights.sum().clamp_min(1)


def geometry_error(pred, ref):
    # Rotations q and -q represent the same Gaussian. Position has higher weight than color.
    xyz = F.smooth_l1_loss(pred[..., :3], ref[..., :3], reduction="none", beta=.05).mean(dim=-1)
    scale = F.smooth_l1_loss(pred[..., 3:6], ref[..., 3:6], reduction="none", beta=.3).mean(dim=-1)
    quat = 1 - (pred[..., 6:10] * ref[..., 6:10]).sum(dim=-1).abs().clamp(max=1)
    color_alpha = (pred[..., 10:] - ref[..., 10:]).abs().mean(dim=-1)
    return 8 * xyz + .4 * scale + .2 * quat + 2 * color_alpha


def loss_fn(out, b):
    editable = b["p_allowed"] & b["valid"]
    actions = b["action"]
    action_ce = F.cross_entropy(out["action"].transpose(1, 2), actions, reduction="none")
    # Give the rarer operations a comparable voice without training every keep as a negative edit.
    action_loss = sum(weights_mean(action_ce, editable & (actions == c)) * w
                      for c, w in [(KEEP, 1.5), (UPDATE, 1.), (DELETE, 1.)])
    affected = editable & (actions == UPDATE)
    update_loss = weights_mean(geometry_error(out["update"], b["update"]), affected)
    born = b["birth"]
    birth_ce = F.binary_cross_entropy_with_logits(out["birth"], born.float(), reduction="none")
    birth_loss = weights_mean(birth_ce, born) + 4 * weights_mean(birth_ce, b["g_allowed"] & ~born)
    new_loss = weights_mean(geometry_error(out["new"], b["new"]), born)
    return action_loss + update_loss + birth_loss + new_loss
