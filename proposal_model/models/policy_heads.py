"""Stage 3: Policy heads — Paper conditioned-zone head + Competition equipment heads.

Clearly separates:
1. PAPER CORE (`ConditionedZonePolicyHead`):
   Paper Section 2.3 Stage 3:
       mu_v, log_sigma_v = f_policy^conditioned(h_v^t)   for v in V_c
   Generates per-conditioned-zone continuous Gaussian parameters (mapped in the
   competition to each zone's VAV damper and reheat valve positions).
2. COMPETITION ADAPTATION (`AHUPolicyHead` and `HWSPolicyHead`):
   Generates the competition's hybrid plant actuators:
   - Per-AHU discrete on/off logit + 3 continuous setpoints (SAT, static pressure, recirc)
   - Building-wide HWS discrete on/off logit + 2 continuous setpoints (SWT, diff pressure)
   Weights are shared across all AHUs (`K` can vary across buildings).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from proposal_model.models.encoders import make_activation


@dataclass
class PolicyHeadOutputs:
    """Raw distribution parameters emitted by all policy heads for one timestep."""

    # Paper core conditioned-zone outputs: [V, 2] each
    zone_mu: torch.Tensor
    zone_log_std: torch.Tensor

    # Competition adaptation AHU outputs: [K, 3] continuous, [K] discrete logit
    ahu_mu: torch.Tensor
    ahu_log_std: torch.Tensor
    ahu_discrete_logits: torch.Tensor

    # Competition adaptation HWS outputs: [1, 2] continuous, [1] discrete logit
    hws_mu: torch.Tensor
    hws_log_std: torch.Tensor
    hws_discrete_logits: torch.Tensor


class ConditionedZonePolicyHead(nn.Module):
    """Paper Section 2.3 Stage 3: type-specific Gaussian policy head for conditioned zones."""

    def __init__(
        self,
        hidden_dim: int = 64,
        action_dim: int = 2,  # Competition: [damper, reheat]; Paper: [heat_sp, cool_sp]
        activation: str = "silu",
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
        init_log_std: float = -0.5,
        state_dependent_std: bool = True,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.state_dependent_std = state_dependent_std

        self.trunk = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            make_activation(activation),
        )
        self.mu_head = nn.Linear(hidden_dim, action_dim)
        nn.init.orthogonal_(self.mu_head.weight, gain=0.01)
        nn.init.zeros_(self.mu_head.bias)

        if state_dependent_std:
            self.log_std_head: nn.Linear | None = nn.Linear(hidden_dim, action_dim)
            nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
            nn.init.constant_(self.log_std_head.bias, init_log_std)
            self.log_std_param: nn.Parameter | None = None
        else:
            self.log_std_head = None
            self.log_std_param = nn.Parameter(
                torch.full((action_dim,), float(init_log_std))
            )

    def forward(self, h_zones: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if h_zones.shape[0] == 0:
            empty = h_zones.new_zeros((0, self.action_dim))
            return empty, empty
        z = self.trunk(h_zones)
        mu = self.mu_head(z)
        if self.log_std_head is not None:
            log_std = self.log_std_head(z).clamp(self.log_std_min, self.log_std_max)
        else:
            assert self.log_std_param is not None
            log_std = self.log_std_param.clamp(self.log_std_min, self.log_std_max).expand_as(mu)
        return mu, log_std


class AHUPolicyHead(nn.Module):
    """Competition-specific policy head for Air Handling Units (shared across K AHUs).

    Outputs:
        - Discrete run-command logit (Bernoulli) per AHU
        - 3 continuous Gaussian parameters (SAT, static pressure, recirculation) per AHU
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        activation: str = "silu",
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
        init_log_std: float = -0.5,
        state_dependent_std: bool = True,
    ) -> None:
        super().__init__()
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.state_dependent_std = state_dependent_std

        self.trunk = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            make_activation(activation),
        )
        self.discrete_head = nn.Linear(hidden_dim, 1)
        self.mu_head = nn.Linear(hidden_dim, 3)

        nn.init.orthogonal_(self.discrete_head.weight, gain=0.01)
        nn.init.constant_(self.discrete_head.bias, 0.5)  # slight bias toward ON initially
        nn.init.orthogonal_(self.mu_head.weight, gain=0.01)
        nn.init.zeros_(self.mu_head.bias)

        if state_dependent_std:
            self.log_std_head: nn.Linear | None = nn.Linear(hidden_dim, 3)
            nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
            nn.init.constant_(self.log_std_head.bias, init_log_std)
            self.log_std_param: nn.Parameter | None = None
        else:
            self.log_std_head = None
            self.log_std_param = nn.Parameter(torch.full((3,), float(init_log_std)))

    def forward(
        self, h_ahu: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if h_ahu.shape[0] == 0:
            return (
                h_ahu.new_zeros((0, 3)),
                h_ahu.new_zeros((0, 3)),
                h_ahu.new_zeros((0,)),
            )
        z = self.trunk(h_ahu)
        mu = self.mu_head(z)
        if self.log_std_head is not None:
            log_std = self.log_std_head(z).clamp(self.log_std_min, self.log_std_max)
        else:
            assert self.log_std_param is not None
            log_std = self.log_std_param.clamp(self.log_std_min, self.log_std_max).expand_as(mu)
        logits = self.discrete_head(z).squeeze(-1)
        return mu, log_std, logits


class HWSPolicyHead(nn.Module):
    """Competition-specific policy head for the building-wide Hot Water System.

    Outputs:
        - Discrete pump/boiler run-command logit (Bernoulli)
        - 2 continuous Gaussian parameters (supply water temp, differential pressure)
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        activation: str = "silu",
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
        init_log_std: float = -0.5,
        state_dependent_std: bool = True,
    ) -> None:
        super().__init__()
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.state_dependent_std = state_dependent_std

        self.trunk = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            make_activation(activation),
        )
        self.discrete_head = nn.Linear(hidden_dim, 1)
        self.mu_head = nn.Linear(hidden_dim, 2)

        nn.init.orthogonal_(self.discrete_head.weight, gain=0.01)
        nn.init.constant_(self.discrete_head.bias, 0.5)
        nn.init.orthogonal_(self.mu_head.weight, gain=0.01)
        nn.init.zeros_(self.mu_head.bias)

        if state_dependent_std:
            self.log_std_head: nn.Linear | None = nn.Linear(hidden_dim, 2)
            nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
            nn.init.constant_(self.log_std_head.bias, init_log_std)
            self.log_std_param: nn.Parameter | None = None
        else:
            self.log_std_head = None
            self.log_std_param = nn.Parameter(torch.full((2,), float(init_log_std)))

    def forward(
        self, h_hws: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.trunk(h_hws)
        mu = self.mu_head(z)
        if self.log_std_head is not None:
            log_std = self.log_std_head(z).clamp(self.log_std_min, self.log_std_max)
        else:
            assert self.log_std_param is not None
            log_std = self.log_std_param.clamp(self.log_std_min, self.log_std_max).expand_as(mu)
        logits = self.discrete_head(z).squeeze(-1)
        return mu, log_std, logits
