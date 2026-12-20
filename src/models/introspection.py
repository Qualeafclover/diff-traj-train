"""Introspection: a small MLP that forecasts each weight from its own history.

Sinha et al., "Introspection: Accelerating Neural Network Training By Learning
Weight Evolution", ICLR 2017 (arXiv:1704.04959). The paper's network takes one
weight's values at steps 0, 0.4t, 0.7t and t (scaled by 1000), has one hidden
layer of 40 ReLU units, predicts the weight at step 2t, and is trained with L1
loss on weights sampled 50/25/25 from the top 50%, next 25% and bottom 25% by
how far they moved. Every scalar weight is forecast independently with the same
network.

Defaults follow the paper; each choice it made is a parameter. The windows
themselves come from ``dsets.TrajWindows`` (the paper's setup is
``past: Proportional([0, 0.4, 0.7, 1.0])``, ``future: Ratios([2.0])``).

Example ``task.model`` config:

    model:
      type: Introspection
      params:
        hidden: [40]
        activation: ReLU
        relative: false        # true: values relative to the weight at the cutoff
        normalize: fixed       # fixed: multiply by `scale`; window: divide by each weight's past motion
        scale: 1000.0
        time_features: []      # any of cutoff, horizon, ratio, target
        loss: l1               # l1, mse or huber
        sampling: movement     # movement (paper) or uniform
        weights_per_window: 512   # weights drawn per window for training; null = all
"""
from collections.abc import Sequence

import torch
from torch import nn

TIME_FEATURES = ("cutoff", "horizon", "ratio", "target")
# Features that tell the network which target it is predicting.
TARGET_FEATURES = ("horizon", "ratio", "target")
# Paper's sampling: share of drawn weights from each band of movement rank (top 50%, next 25%, rest).
MOVEMENT_BANDS = ((0.0, 0.5, 0.5), (0.5, 0.75, 0.25), (0.75, 1.0, 0.25))


class Introspection(nn.Module):
    """Per-weight MLP forecaster.

    Args:
        dataset_info: ``TrajWindows.info`` (uses ``past_size``, ``future_size`` and ``max_step``).
        hidden: widths of the hidden layers.
        activation: name of a ``torch.nn`` activation module.
        relative: feed values relative to the weight at the cutoff and predict the change
            from it; the cutoff value itself (always 0) is dropped from the inputs.
        normalize: ``fixed`` multiplies values by ``scale``; ``window`` divides each weight's
            values by the RMS of its past values around the cutoff (needs ``relative``).
        scale: multiplier for ``fixed``.
        scale_floor: smallest divisor for ``window``, so weights that barely move don't blow up.
        time_features: extra inputs, each step divided by ``max_step``:
            ``cutoff`` (training progress), ``horizon`` (target - cutoff), ``target``,
            and ``ratio`` (target / cutoff, the paper's 2 for 2t).
        loss: ``l1`` (paper), ``mse`` or ``huber``, on normalized values.
        sampling: ``movement`` draws weights per window as in the paper; ``uniform`` at random.
        weights_per_window: weights drawn from each window per training step; None = all
            (only with ``uniform``).
    """

    def __init__(
        self,
        dataset_info: dict,
        hidden: Sequence[int] = (40,),
        activation: str = "ReLU",
        relative: bool = False,
        normalize: str = "fixed",
        scale: float = 1000.0,
        scale_floor: float = 1e-8,
        time_features: Sequence[str] = (),
        loss: str = "l1",
        sampling: str = "movement",
        weights_per_window: int | None = 512,
    ):
        super().__init__()
        time_features = tuple(time_features)
        if normalize not in ("fixed", "window"):
            raise ValueError(f"normalize must be fixed or window, got {normalize}")
        if normalize == "window" and not relative:
            raise ValueError("normalize=window needs relative=true (raw values are not centred on the motion)")
        if unknown := set(time_features) - set(TIME_FEATURES):
            raise ValueError(f"Unknown time features {sorted(unknown)}; choose from {TIME_FEATURES}")
        if dataset_info["future_size"] > 1 and not set(time_features) & set(TARGET_FEATURES):
            raise ValueError(
                f"{dataset_info['future_size']} targets per window but no target feature "
                f"(one of {TARGET_FEATURES}) to tell them apart"
            )
        if loss not in ("l1", "mse", "huber"):
            raise ValueError(f"loss must be l1, mse or huber, got {loss}")
        if sampling not in ("movement", "uniform"):
            raise ValueError(f"sampling must be movement or uniform, got {sampling}")
        if sampling == "movement" and weights_per_window is None:
            raise ValueError("sampling=movement needs weights_per_window")
        if relative and dataset_info["past_size"] < 2:
            raise ValueError("relative=true needs at least 2 past snapshots")

        self.relative = relative
        self.normalize = normalize
        self.scale = float(scale)
        self.scale_floor = float(scale_floor)
        self.time_features = time_features
        self.loss = loss
        self.sampling = sampling
        self.weights_per_window = weights_per_window
        self.max_step = float(dataset_info["max_step"])

        widths = [dataset_info["past_size"] - int(relative) + len(time_features), *hidden]
        layers = []
        for width_in, width_out in zip(widths[:-1], widths[1:]):
            layers += [nn.Linear(width_in, width_out), getattr(nn, activation)()]
        layers.append(nn.Linear(widths[-1], 1))
        self.net = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[..., inputs] -> [...]: one normalized prediction per row."""
        return self.net(features).squeeze(-1)

    # Representation -------------------------------------------------------

    def _normalize(self, past: torch.Tensor):
        """past [B, K, P] -> inputs [B, P, K'], offset [B, P] and divisor [B, P].

        Normalized value = (value - offset) / divisor; the same map applies to targets.
        """
        last = past[:, -1]
        if self.relative:
            values = past[:, :-1] - last[:, None]
            offset = last
        else:
            values = past
            offset = torch.zeros_like(last)
        if self.normalize == "fixed":
            divisor = torch.full_like(last, 1.0 / self.scale)
        else:
            divisor = values.pow(2).mean(dim=1).sqrt().clamp_min(self.scale_floor)
        return (values / divisor[:, None]).transpose(1, 2), offset, divisor

    def _time(self, past_steps: torch.Tensor, target_steps: torch.Tensor) -> torch.Tensor:
        """past_steps [B, K], target_steps [B, T] -> time features [B, T, F]."""
        cutoff = past_steps[:, -1:].to(torch.float32)
        target = target_steps.to(torch.float32)
        columns = {
            "cutoff": (cutoff / self.max_step).expand_as(target),
            "horizon": (target - cutoff) / self.max_step,
            "ratio": target / cutoff.clamp_min(1.0),
            "target": target / self.max_step,
        }
        if not self.time_features:
            return target.new_zeros(*target.shape, 0)
        return torch.stack([columns[name] for name in self.time_features], dim=-1)

    def _predict_normalized(self, inputs: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """inputs [B, P, K'], time [B, T, F] -> normalized predictions [B, P, T]."""
        batch, weights, _ = inputs.shape
        targets = time.shape[1]
        features = torch.cat(
            [
                inputs[:, :, None, :].expand(batch, weights, targets, inputs.shape[2]),
                time[:, None].expand(batch, weights, targets, time.shape[2]),
            ],
            dim=-1,
        )
        return self(features)

    def _draw_weights(self, past: torch.Tensor) -> torch.Tensor | None:
        """Indices [B, n] of the weights to train on in each window, or None for all."""
        if self.weights_per_window is None:
            return None
        batch, _, weights = past.shape
        n = min(self.weights_per_window, weights)
        if self.sampling == "uniform":
            return torch.rand(batch, weights, device=past.device).argsort(dim=1)[:, :n]
        # Rank weights by how far they moved over the past window (step 0 to t for the paper's inputs).
        order = (past[:, -1] - past[:, 0]).abs().argsort(dim=1, descending=True)
        drawn = []
        counts = [round(n * share) for _, _, share in MOVEMENT_BANDS]
        counts[0] += n - sum(counts)
        for (low, high, _), count in zip(MOVEMENT_BANDS, counts):
            start, end = int(low * weights), max(int(high * weights), int(low * weights) + 1)
            ranks = torch.randint(start, end, (batch, count), device=past.device)
            drawn.append(order.gather(1, ranks))
        return torch.cat(drawn, dim=1)

    # Interface used by the task and the forecaster --------------------------

    def training_loss(self, batch: dict, sample: bool = True) -> torch.Tensor:
        """Loss on normalized values over the targets present in each window.

        With ``sample`` (training), only the drawn weights count; without it
        (validation), every weight counts equally.
        """
        past, future, mask = batch["past"], batch["future"], batch["future_mask"]
        inputs, offset, divisor = self._normalize(past)
        targets = ((future - offset[:, None]) / divisor[:, None]).transpose(1, 2)  # [B, P, T]

        drawn = self._draw_weights(past) if sample else None
        if drawn is not None:
            inputs = inputs.gather(1, drawn[..., None].expand(-1, -1, inputs.shape[2]))
            targets = targets.gather(1, drawn[..., None].expand(-1, -1, targets.shape[2]))

        predicted = self._predict_normalized(inputs, self._time(batch["past_steps"], batch["future_steps"]))
        if self.loss == "l1":
            error = (predicted - targets).abs()
        elif self.loss == "mse":
            error = (predicted - targets).pow(2)
        else:
            error = nn.functional.smooth_l1_loss(predicted, targets, reduction="none")
        weight = mask[:, None, :].to(error.dtype).expand_as(error)
        return (error * weight).sum() / weight.sum().clamp_min(1.0)

    @torch.no_grad()
    def forecast(self, past: torch.Tensor, past_steps: torch.Tensor, target_steps: torch.Tensor) -> torch.Tensor:
        """Predict raw weights at ``target_steps``.

        Args:
            past: [B, K, P] snapshots from the same past selector used in training.
            past_steps: [K] or [B, K].
            target_steps: [T] or [B, T].

        Returns:
            [B, T, P]
        """
        if not set(self.time_features) & set(TARGET_FEATURES) and target_steps.shape[-1] > 1:
            raise ValueError(
                "This model has no target feature, so it only knows the one target it was trained on "
                f"and can't forecast {target_steps.shape[-1]} different targets; add one of {TARGET_FEATURES}"
            )
        batch = past.shape[0]
        if past_steps.dim() == 1:
            past_steps = past_steps.expand(batch, -1)
        if target_steps.dim() == 1:
            target_steps = target_steps.expand(batch, -1)
        inputs, offset, divisor = self._normalize(past)
        predicted = self._predict_normalized(inputs, self._time(past_steps, target_steps))  # [B, P, T]
        return (offset[..., None] + predicted * divisor[..., None]).transpose(1, 2)
