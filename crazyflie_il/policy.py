"""Camera-only policies returning one score per supported pilot command."""

import math

import torch
from torch import nn


class CameraGridPool(nn.AdaptiveAvgPool2d):
    """Preserve adaptive pooling bins on Metal for non-divisible feature maps."""
    def forward(self, features):
        height, width = features.shape[-2:]
        rows, columns = self.output_size
        if features.device.type == 'mps' and (height % rows or width % columns):
            # Metal only implements divisible adaptive pooling. Use the same
            # PyTorch operator on CPU for this layer, preserving its gradient.
            return super().forward(features.cpu()).to(features.device)
        return super().forward(features)


def camera_layers(grid=(3, 4)):
    layers = []
    in_channels = 3
    for out_channels in (16, 32, 48, 64):
        layers.extend([
            nn.Conv2d(in_channels, out_channels, 5, stride=2, padding=2),
            nn.GroupNorm(4, out_channels),
            nn.ReLU(),
        ])
        in_channels = out_channels
    # Preserve the position of obstacles in the camera view.
    return [*layers, CameraGridPool(grid), nn.Flatten(),
            nn.Linear(64 * grid[0] * grid[1], 96), nn.ReLU()]


class CameraPolicy(nn.Sequential):
    def __init__(self, num_actions, grid=(3, 4)):
        super().__init__(*camera_layers(grid), nn.Linear(96, num_actions))


class FlowPolicy(nn.Module):
    """Conditional flow matching on the varying coordinates of one velocity command.

    Inference integrates the same Gaussian probes for every observation and averages
    their soft nearest-command assignments. This makes replay deterministic and
    restricts outputs to the training command vocabulary.
    """

    def __init__(self, actions):
        super().__init__()
        table = torch.as_tensor(actions, dtype=torch.float32)
        axes = torch.where(table.amax(0) > table.amin(0))[0]
        if not len(axes):
            raise ValueError("Flow matching needs more than one distinct action.")
        scale = table[:, axes].abs().amax(dim=0)
        self.register_buffer("axes", axes)
        self.register_buffer("scale", scale)
        self.register_buffer("commands", table[:, axes] / scale)
        quantiles = torch.quasirandom.SobolEngine(len(axes), scramble=True, seed=0).draw(32)
        self.register_buffer("probes", math.sqrt(2.) * torch.erfinv(2 * quantiles.clamp(1e-6, 1-1e-6) - 1))
        self.encoder = nn.Sequential(*camera_layers())
        self.field = nn.Sequential(nn.Linear(96 + len(axes) + 3, 128), nn.SiLU(),
                                   nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, len(axes)))

    def velocity(self, context, point, time):
        phase = math.pi * time
        return self.field(torch.cat((context, point, time, phase.sin(), phase.cos()), dim=-1))

    def matching_loss(self, context, action):
        target = action[:, self.axes] / self.scale
        source = torch.randn_like(target)
        time = torch.rand_like(target[:, :1])
        point = torch.lerp(source, target, time)
        return nn.functional.mse_loss(self.velocity(context, point, time), target - source)

    def command_scores(self, context):
        point = self.probes.expand(len(context), -1, -1)
        features = context.unsqueeze(1).expand(-1, point.shape[1], -1)
        steps = 8
        for step in range(steps):
            time = point.new_full((*point.shape[:2], 1), step / steps)
            point = point + self.velocity(features, point, time) / steps
        distance_sq = (point.unsqueeze(2) - self.commands).square().sum(-1)
        probabilities = (-distance_sq / (2 * .25**2)).softmax(-1).mean(1)
        return probabilities.clamp_min(1e-12).log()

    def forward(self, image):
        return self.command_scores(self.encoder(image))


def make_policy(kind, actions, *, imagenet=False):
    if imagenet and kind != "resnet18":
        raise ValueError("ImageNet initialization is available for ResNet-18.")
    if kind == "resnet18":
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1 if imagenet else None
        model = resnet18(weights=weights)
        # Keep left and right features separate for steering decisions.
        model.avgpool = CameraGridPool((1, 2))
        model.fc = nn.Linear(model.fc.in_features * 2, len(actions))
        return model
    if kind == "classifier":
        return CameraPolicy(len(actions))
    if kind == "spatial":
        return CameraPolicy(len(actions), grid=(4, 8))
    if kind == "flow":
        return FlowPolicy(actions)
    raise ValueError(f"Unknown policy type {kind!r}")


def mirror_permutation(actions):
    """For each real command, locate its reflected counterpart in the output table."""
    table = torch.as_tensor(actions, dtype=torch.float64)
    reflected = table * table.new_tensor([1., -1., 1., -1.])
    matches = (reflected[:, None] - table).abs().amax(-1) < 1e-5
    if not (matches.sum(1) == 1).all():
        raise ValueError("Mirrored inference needs one counterpart for every action")
    return matches.long().argmax(dim=1)


class AveragedPolicy(nn.Module):
    """Average member probabilities, optionally adding their predictions on mirrored views."""
    def __init__(self, members, actions, mirror=False):
        super().__init__()
        if not members:
            raise ValueError("An averaged policy needs at least one member")
        self.members = nn.ModuleList(members)
        self.mirror = mirror
        permutation = mirror_permutation(actions) if mirror else None
        self.register_buffer("permutation", permutation, persistent=False)

    def forward(self, image):
        views = torch.cat((image, image.flip([-1]))) if self.mirror else image
        probabilities = []
        for member in self.members:
            p = member(views).softmax(-1)
            if self.mirror:
                original, reflected = p.chunk(2)
                p = (original + reflected[:, self.permutation]) * .5
            probabilities.append(p)
        return torch.stack(probabilities).mean(0).clamp_min(1e-12).log()


def load_policy(checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    actions = torch.as_tensor(saved["stats"]["action_set"])
    if actions.ndim != 2 or actions.shape[1] != 4 or not len(actions) or not torch.isfinite(actions).all():
        raise ValueError("Checkpoint must contain finite [vx, vy, vz, yaw_rate] commands.")
    kind = saved.get("policy_type", "classifier")
    if kind == "average":
        members = [make_policy(member_type, actions) for member_type in saved["member_types"]]
        model = AveragedPolicy(members, actions, mirror=saved["mirror"])
    else:
        model = make_policy(kind, actions)
    model.load_state_dict(saved["model"])
    return model.eval(), saved
