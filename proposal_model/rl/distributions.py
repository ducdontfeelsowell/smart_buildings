"""Hybrid action probability distributions for PPO on NeurIPS 2026 Smart Buildings.

Provides mathematically consistent sampling, exact log-probability (including the
change-of-variables Jacobian for Tanh-squashed Gaussians), entropy estimation,
and deterministic inference across:
    - Bounded continuous controls in [-1, 1]: `SquashedNormal` (Tanh-Gaussian)
    - Binary discrete controls in {0, 1}: `torch.distributions.Bernoulli`
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.distributions import Bernoulli, Normal

from proposal_model.competition.action_adapter import EntityActions
from proposal_model.models.policy_heads import PolicyHeadOutputs

_EPS = 1e-6


@dataclass
class HybridActionSample:
    """Stores both bounded environment actions and pre-tanh raw continuous latents.

    Storing the pre-tanh Gaussian samples `*_raw` avoids numerical `atanh`
    saturation when recomputing exact PPO log-probabilities during minibatch updates.
    """

    # Bounded continuous actions in (-1, 1)
    zone_continuous: torch.Tensor  # [V, 2]
    ahu_continuous: torch.Tensor  # [K, 3]
    hws_continuous: torch.Tensor  # [1, 2]

    # Pre-tanh unconstrained Gaussian samples
    zone_raw: torch.Tensor  # [V, 2]
    ahu_raw: torch.Tensor  # [K, 3]
    hws_raw: torch.Tensor  # [1, 2]

    # Binary discrete actions in {0, 1} (float32 tensors for Bernoulli.log_prob)
    ahu_discrete: torch.Tensor  # [K]
    hws_discrete: torch.Tensor  # [1]

    def to(self, device: torch.device | str) -> "HybridActionSample":
        return HybridActionSample(
            zone_continuous=self.zone_continuous.to(device),
            ahu_continuous=self.ahu_continuous.to(device),
            hws_continuous=self.hws_continuous.to(device),
            zone_raw=self.zone_raw.to(device),
            ahu_raw=self.ahu_raw.to(device),
            hws_raw=self.hws_raw.to(device),
            ahu_discrete=self.ahu_discrete.to(device),
            hws_discrete=self.hws_discrete.to(device),
        )

    def detach(self) -> "HybridActionSample":
        return HybridActionSample(
            zone_continuous=self.zone_continuous.detach(),
            ahu_continuous=self.ahu_continuous.detach(),
            hws_continuous=self.hws_continuous.detach(),
            zone_raw=self.zone_raw.detach(),
            ahu_raw=self.ahu_raw.detach(),
            hws_raw=self.hws_raw.detach(),
            ahu_discrete=self.ahu_discrete.detach(),
            hws_discrete=self.hws_discrete.detach(),
        )

    def active_action_dims(self, mask_off_continuous: bool = True) -> float:
        """Return count of active action dimensions for this sample."""
        base_dims = float(
            self.zone_continuous.numel()
            + self.ahu_discrete.numel()
            + self.hws_discrete.numel()
        )
        if mask_off_continuous:
            ahu_active = float(self.ahu_discrete.sum().item()) * float(
                self.ahu_continuous.shape[-1]
            )
            hws_active = float(self.hws_discrete.sum().item()) * float(
                self.hws_continuous.shape[-1]
            )
            return max(base_dims + ahu_active + hws_active, 1.0)
        return max(
            base_dims
            + float(self.ahu_continuous.numel() + self.hws_continuous.numel()),
            1.0,
        )

    def to_entity_actions(self) -> EntityActions:
        return EntityActions(
            zone_continuous=self.zone_continuous,
            ahu_continuous=self.ahu_continuous,
            ahu_discrete=self.ahu_discrete.to(torch.int32),
            hws_continuous=self.hws_continuous.squeeze(0),
            hws_discrete=self.hws_discrete.to(torch.int32),
        )


class SquashedNormal:
    """Tanh-squashed diagonal Normal distribution strictly bounded to (-1, 1).

    For u ~ Normal(mu, sigma) and a = tanh(u):
        log p(a) = log Normal(u; mu, sigma) - sum log(1 - tanh(u)^2 + eps)
    Using the numerically stable identity:
        log(1 - tanh(u)^2) = 2 * (log(2) - u - softplus(-2u)).
    """

    def __init__(self, mu: torch.Tensor, log_std: torch.Tensor) -> None:
        self.mu = mu
        self.log_std = log_std
        self.std = torch.exp(log_std)
        self.base = Normal(self.mu, self.std)

    def sample(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(bounded_action, pre_tanh_raw)`."""
        if self.mu.numel() == 0:
            return self.mu, self.mu
        raw = self.base.rsample()
        bounded = torch.tanh(raw)
        return bounded, raw

    def deterministic(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return deterministic mode `(tanh(mu), mu)`."""
        if self.mu.numel() == 0:
            return self.mu, self.mu
        return torch.tanh(self.mu), self.mu

    @staticmethod
    def _tanh_log_det_jacobian(raw: torch.Tensor) -> torch.Tensor:
        # Stable form of log(1 - tanh(u)^2) without catastrophic cancellation near |a| -> 1.
        return 2.0 * (
            torch.log(torch.tensor(2.0, device=raw.device, dtype=raw.dtype))
            - raw
            - torch.nn.functional.softplus(-2.0 * raw)
        )

    @staticmethod
    def _apply_row_mask(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            return values
        m = mask.to(device=values.device, dtype=values.dtype)
        while m.ndim < values.ndim:
            m = m.unsqueeze(-1)
        return values * m

    def log_prob_from_raw(
        self, raw: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Exact change-of-variables log-probability evaluated at pre-tanh sample `raw`."""
        if raw.numel() == 0:
            return raw.new_zeros(())
        base_lp = self.base.log_prob(raw)
        log_det = self._tanh_log_det_jacobian(raw)
        return self._apply_row_mask(base_lp - log_det, mask).sum()

    def log_prob_from_bounded(
        self, action: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Exact log-probability from bounded action in (-1, 1) via clamped `atanh`."""
        if action.numel() == 0:
            return action.new_zeros(())
        clipped = action.clamp(-1.0 + _EPS, 1.0 - _EPS)
        raw = 0.5 * (torch.log1p(clipped) - torch.log1p(-clipped))
        return self.log_prob_from_raw(raw, mask=mask)

    def entropy(self, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return scalar entropy proxy (base Normal entropy + exact expected Jacobian approx).

        Note: Tanh-Normal has no closed-form differential entropy; we evaluate the
        Monte Carlo unbiased entropy `E[-log p(a)]` using a reparameterized sample
        when differentiable or fallback to base Normal entropy for empty tensors.
        """
        if self.mu.numel() == 0:
            return self.mu.new_zeros(())
        _, raw = self.sample()
        # Reparameterized 1-sample unbiased estimate of H[tanh(N(mu, std))]:
        # H = H_base + E[log(1 - tanh(u)^2)]
        return self._apply_row_mask(
            self.base.entropy() + self._tanh_log_det_jacobian(raw), mask
        ).sum()


class HybridHVACDistribution:
    """Factorized joint distribution over all competition hybrid HVAC actuators."""

    def __init__(
        self,
        outputs: PolicyHeadOutputs,
        mask_off_continuous_actions: bool = True,
    ) -> None:
        self.outputs = outputs
        self.mask_off_continuous_actions = mask_off_continuous_actions
        self.zone_dist = SquashedNormal(outputs.zone_mu, outputs.zone_log_std)
        self.ahu_cont_dist = SquashedNormal(outputs.ahu_mu, outputs.ahu_log_std)
        self.hws_cont_dist = SquashedNormal(outputs.hws_mu, outputs.hws_log_std)
        self.ahu_disc_dist = Bernoulli(logits=outputs.ahu_discrete_logits)
        self.hws_disc_dist = Bernoulli(logits=outputs.hws_discrete_logits)

    @property
    def num_action_dims(self) -> int:
        return (
            self.outputs.zone_mu.numel()
            + self.outputs.ahu_mu.numel()
            + self.outputs.hws_mu.numel()
            + self.outputs.ahu_discrete_logits.numel()
            + self.outputs.hws_discrete_logits.numel()
        )

    def sample(self) -> HybridActionSample:
        zone_c, zone_raw = self.zone_dist.sample()
        ahu_c, ahu_raw = self.ahu_cont_dist.sample()
        hws_c, hws_raw = self.hws_cont_dist.sample()
        ahu_d = (
            self.ahu_disc_dist.sample()
            if self.outputs.ahu_discrete_logits.numel() > 0
            else self.outputs.ahu_discrete_logits.new_zeros((0,))
        )
        hws_d = (
            self.hws_disc_dist.sample()
            if self.outputs.hws_discrete_logits.numel() > 0
            else self.outputs.hws_discrete_logits.new_zeros((0,))
        )
        return HybridActionSample(
            zone_continuous=zone_c,
            ahu_continuous=ahu_c,
            hws_continuous=hws_c,
            zone_raw=zone_raw,
            ahu_raw=ahu_raw,
            hws_raw=hws_raw,
            ahu_discrete=ahu_d,
            hws_discrete=hws_d,
        )

    def deterministic(self) -> HybridActionSample:
        zone_c, zone_raw = self.zone_dist.deterministic()
        ahu_c, ahu_raw = self.ahu_cont_dist.deterministic()
        hws_c, hws_raw = self.hws_cont_dist.deterministic()
        ahu_d = (self.outputs.ahu_discrete_logits > 0.0).to(torch.float32)
        hws_d = (self.outputs.hws_discrete_logits > 0.0).to(torch.float32)
        return HybridActionSample(
            zone_continuous=zone_c,
            ahu_continuous=ahu_c,
            hws_continuous=hws_c,
            zone_raw=zone_raw,
            ahu_raw=ahu_raw,
            hws_raw=hws_raw,
            ahu_discrete=ahu_d,
            hws_discrete=hws_d,
        )

    def log_prob(self, sample: HybridActionSample) -> torch.Tensor:
        """Exact joint log-probability summed across all active discrete and continuous outputs.

        When `mask_off_continuous_actions=True`, continuous AHU and HWS log-probabilities
        are masked by their corresponding discrete run command (`0` = OFF -> zero log_prob
        and zero gradient on continuous setpoints).
        """
        ahu_mask = sample.ahu_discrete if self.mask_off_continuous_actions else None
        hws_mask = sample.hws_discrete if self.mask_off_continuous_actions else None
        lp = (
            self.zone_dist.log_prob_from_raw(sample.zone_raw)
            + self.ahu_cont_dist.log_prob_from_raw(sample.ahu_raw, mask=ahu_mask)
            + self.hws_cont_dist.log_prob_from_raw(sample.hws_raw, mask=hws_mask)
        )
        if sample.ahu_discrete.numel() > 0:
            lp = lp + self.ahu_disc_dist.log_prob(sample.ahu_discrete).sum()
        if sample.hws_discrete.numel() > 0:
            lp = lp + self.hws_disc_dist.log_prob(sample.hws_discrete).sum()
        return lp

    def entropy(
        self,
        mean_per_dim: bool = True,
        sample: HybridActionSample | None = None,
    ) -> torch.Tensor:
        """Joint entropy (optionally normalized by active action dims for building-size invariance)."""
        if self.mask_off_continuous_actions:
            if sample is not None:
                ahu_mask = sample.ahu_discrete
                hws_mask = sample.hws_discrete
            else:
                ahu_mask = torch.sigmoid(self.outputs.ahu_discrete_logits).detach()
                hws_mask = torch.sigmoid(self.outputs.hws_discrete_logits).detach()
        else:
            ahu_mask = None
            hws_mask = None

        ent = (
            self.zone_dist.entropy()
            + self.ahu_cont_dist.entropy(mask=ahu_mask)
            + self.hws_cont_dist.entropy(mask=hws_mask)
        )
        if self.outputs.ahu_discrete_logits.numel() > 0:
            ent = ent + self.ahu_disc_dist.entropy().sum()
        if self.outputs.hws_discrete_logits.numel() > 0:
            ent = ent + self.hws_disc_dist.entropy().sum()
        if mean_per_dim:
            if ahu_mask is not None and hws_mask is not None:
                active_dims = (
                    float(
                        self.outputs.zone_mu.numel()
                        + self.outputs.ahu_discrete_logits.numel()
                        + self.outputs.hws_discrete_logits.numel()
                    )
                    + ahu_mask.sum() * float(self.outputs.ahu_mu.shape[-1])
                    + hws_mask.sum() * float(self.outputs.hws_mu.shape[-1])
                )
                return ent / active_dims.clamp(min=1.0)
            return ent / float(max(self.num_action_dims, 1))
        return ent
