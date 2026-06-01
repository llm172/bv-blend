from __future__ import annotations

import enum
import hashlib
from collections import defaultdict
from typing import Any, Iterable, Optional, Tuple

import torch


class AdvantageEstimator(str, enum.Enum):
    GAE = "gae"
    GRPO = "grpo"
    BV_BLEND = "bv_blend"

    @classmethod
    def normalize(cls, value: "AdvantageEstimator | str") -> "AdvantageEstimator":
        if isinstance(value, cls):
            return value
        return cls(str(value))


ADV_ESTIMATOR_REGISTRY: dict[str, Any] = {}
_BV_BLEND_STATE_CACHE: dict[tuple[Any, ...], "BVBlendEMAState"] = {}


def register_adv_est(name_or_enum: str | AdvantageEstimator):
    def decorator(fn):
        name = name_or_enum.value if isinstance(name_or_enum, AdvantageEstimator) else str(name_or_enum)
        if name in ADV_ESTIMATOR_REGISTRY and ADV_ESTIMATOR_REGISTRY[name] is not fn:
            raise ValueError(f"Advantage estimator already registered: {name}")
        ADV_ESTIMATOR_REGISTRY[name] = fn
        return fn

    return decorator


def get_adv_estimator_fn(name_or_enum: str | AdvantageEstimator):
    name = name_or_enum.value if isinstance(name_or_enum, AdvantageEstimator) else str(name_or_enum)
    if name not in ADV_ESTIMATOR_REGISTRY:
        raise ValueError(f"Unknown advantage estimator: {name}")
    return ADV_ESTIMATOR_REGISTRY[name]


class BVBlendEMAState:
    """Cluster-conditioned EMA reward moments used by BV-Blend.

    The state follows the paper:
        m1(k) <- EMA of reward means
        m2(k) <- EMA of reward second raw moments
        n_eff(k) <- EMA effective mass

    Advantages are computed from the pre-update state. Callers that need strict
    post-optimizer ordering can call compute_bv_blend_outcome_advantage with
    update_state=False, then call update_from_batch after the policy update.
    """

    def __init__(
        self,
        num_clusters: int,
        gamma: float = 0.9,
        temperature: float = 0.1,
        n0: float = 8.0,
        v_prior: float = 0.25,
        delta_n: float = 1.0,
        delta: float = 1e-8,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        if num_clusters <= 0:
            raise ValueError("num_clusters must be positive")
        if not 0.0 < gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if n0 <= 0.0:
            raise ValueError("n0 must be positive")
        if v_prior < 0.0:
            raise ValueError("v_prior must be non-negative")
        if delta_n <= 0.0:
            raise ValueError("delta_n must be positive")
        if delta <= 0.0:
            raise ValueError("delta must be positive")

        self.num_clusters = int(num_clusters)
        self.gamma = float(gamma)
        self.temperature = float(temperature)
        self.n0 = float(n0)
        self.v_prior = float(v_prior)
        self.delta_n = float(delta_n)
        self.delta = float(delta)
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.dtype = dtype

        self.m1 = torch.zeros(self.num_clusters, device=self.device, dtype=self.dtype)
        self.m2 = torch.zeros(self.num_clusters, device=self.device, dtype=self.dtype)
        self.n_eff = torch.zeros(self.num_clusters, device=self.device, dtype=self.dtype)
        self.seen = torch.zeros(self.num_clusters, device=self.device, dtype=torch.bool)

    def to(self, device: torch.device | str) -> "BVBlendEMAState":
        self.device = torch.device(device)
        self.m1 = self.m1.to(self.device)
        self.m2 = self.m2.to(self.device)
        self.n_eff = self.n_eff.to(self.device)
        self.seen = self.seen.to(self.device)
        return self

    def state_dict(self) -> dict[str, Any]:
        return {
            "num_clusters": self.num_clusters,
            "gamma": self.gamma,
            "temperature": self.temperature,
            "n0": self.n0,
            "v_prior": self.v_prior,
            "delta_n": self.delta_n,
            "delta": self.delta,
            "m1": self.m1.detach().clone(),
            "m2": self.m2.detach().clone(),
            "n_eff": self.n_eff.detach().clone(),
            "seen": self.seen.detach().clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state["num_clusters"]) != self.num_clusters:
            raise ValueError("state num_clusters does not match this BVBlendEMAState")
        for name in ("gamma", "temperature", "n0", "v_prior", "delta_n", "delta"):
            setattr(self, name, float(state[name]))
        self.m1.copy_(state["m1"].to(device=self.device, dtype=self.dtype))
        self.m2.copy_(state["m2"].to(device=self.device, dtype=self.dtype))
        self.n_eff.copy_(state["n_eff"].to(device=self.device, dtype=self.dtype))
        self.seen.copy_(state["seen"].to(device=self.device, dtype=torch.bool))

    def update_from_batch(self, cluster_ids: torch.Tensor, rewards: torch.Tensor) -> None:
        """Update EMA moments from one rollout batch.

        Args:
            cluster_ids: Tensor of shape (batch,) with values in [0, K).
            rewards: Outcome reward tensor of shape (batch,).
        """
        cluster_ids = cluster_ids.detach().to(device=self.device, dtype=torch.long).view(-1)
        rewards = rewards.detach().to(device=self.device, dtype=self.dtype).view(-1)
        if cluster_ids.numel() != rewards.numel():
            raise ValueError("cluster_ids and rewards must have the same number of elements")
        if cluster_ids.numel() == 0:
            return
        if torch.any((cluster_ids < 0) | (cluster_ids >= self.num_clusters)):
            raise ValueError("cluster_ids must be in [0, num_clusters)")

        with torch.no_grad():
            for k in torch.unique(cluster_ids).tolist():
                mask = cluster_ids == int(k)
                reward_k = rewards[mask]
                count = float(reward_k.numel())
                mean = reward_k.mean()
                second_raw = (reward_k * reward_k).mean()

                if not bool(self.seen[int(k)]):
                    self.m1[int(k)] = mean
                    self.m2[int(k)] = mean * mean + self.v_prior
                    self.n_eff[int(k)] = self.n0
                    self.seen[int(k)] = True
                    continue

                g = self.gamma
                self.m1[int(k)] = (1.0 - g) * self.m1[int(k)] + g * mean
                self.m2[int(k)] = (1.0 - g) * self.m2[int(k)] + g * second_raw
                self.n_eff[int(k)] = (1.0 - g) * self.n_eff[int(k)] + g * count


def _config_get(config: Any, name: str, default: Any) -> Any:
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def build_bv_blend_state(config: Any = None, device: Optional[torch.device] = None) -> BVBlendEMAState:
    return BVBlendEMAState(
        num_clusters=int(_config_get(config, "bv_blend_K", _config_get(config, "bv_blend_num_clusters", 1024))),
        gamma=float(_config_get(config, "bv_blend_gamma", 0.9)),
        temperature=float(_config_get(config, "bv_blend_T", _config_get(config, "bv_blend_temperature", 0.1))),
        n0=float(_config_get(config, "bv_blend_N0", _config_get(config, "bv_blend_n0", 8.0))),
        v_prior=float(_config_get(config, "bv_blend_V_prior", _config_get(config, "bv_blend_v_prior", 0.25))),
        delta_n=float(_config_get(config, "bv_blend_delta_N", _config_get(config, "bv_blend_delta_n", 1.0))),
        delta=float(_config_get(config, "bv_blend_delta", 1e-8)),
        device=device,
    )


def _bv_blend_state_cache_key(config: Any = None, device: Optional[torch.device] = None) -> tuple[Any, ...]:
    return (
        str(torch.device("cpu") if device is None else torch.device(device)),
        int(_config_get(config, "bv_blend_K", _config_get(config, "bv_blend_num_clusters", 1024))),
        float(_config_get(config, "bv_blend_gamma", 0.9)),
        float(_config_get(config, "bv_blend_T", _config_get(config, "bv_blend_temperature", 0.1))),
        float(_config_get(config, "bv_blend_N0", _config_get(config, "bv_blend_n0", 8.0))),
        float(_config_get(config, "bv_blend_V_prior", _config_get(config, "bv_blend_v_prior", 0.25))),
        float(_config_get(config, "bv_blend_delta_N", _config_get(config, "bv_blend_delta_n", 1.0))),
        float(_config_get(config, "bv_blend_delta", 1e-8)),
    )


def get_default_bv_blend_state(config: Any = None, device: Optional[torch.device] = None) -> BVBlendEMAState:
    key = _bv_blend_state_cache_key(config, device)
    if key not in _BV_BLEND_STATE_CACHE:
        _BV_BLEND_STATE_CACHE[key] = build_bv_blend_state(config, device=device)
    return _BV_BLEND_STATE_CACHE[key]


def reset_default_bv_blend_state(config: Any = None, device: Optional[torch.device] = None) -> None:
    key = _bv_blend_state_cache_key(config, device)
    _BV_BLEND_STATE_CACHE.pop(key, None)


def _as_list(index: Any) -> list[Any]:
    if isinstance(index, torch.Tensor):
        return index.detach().cpu().view(-1).tolist()
    if hasattr(index, "tolist"):
        values = index.tolist()
        return values if isinstance(values, list) else [values]
    return list(index)


def _stable_hash_to_int(value: Any) -> int:
    data = str(value).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little", signed=False)


def cluster_ids_from_index(index: Any, num_clusters: int, device: torch.device) -> torch.Tensor:
    """Deterministic fallback cluster assignment.

    Production runs should pass semantic K-means cluster IDs from the data
    pipeline. This fallback keeps the implementation runnable when only verl's
    prompt uid/index field is available.
    """
    values = _as_list(index)
    cluster_ids = [_stable_hash_to_int(v) % num_clusters for v in values]
    return torch.tensor(cluster_ids, device=device, dtype=torch.long)


def _group_mean_var(scores: torch.Tensor, index: Any) -> tuple[torch.Tensor, torch.Tensor]:
    keys = _as_list(index)
    if len(keys) != scores.numel():
        raise ValueError("index length must match batch size")

    grouped: dict[Any, list[torch.Tensor]] = defaultdict(list)
    for key, score in zip(keys, scores):
        grouped[key].append(score)

    means_by_key: dict[Any, torch.Tensor] = {}
    vars_by_key: dict[Any, torch.Tensor] = {}
    for key, values in grouped.items():
        stacked = torch.stack(values)
        mean = stacked.mean()
        var = (stacked * stacked).mean() - mean * mean
        means_by_key[key] = mean
        vars_by_key[key] = torch.clamp(var, min=0.0)

    local_mean = torch.stack([means_by_key[key] for key in keys]).to(device=scores.device, dtype=scores.dtype)
    local_var = torch.stack([vars_by_key[key] for key in keys]).to(device=scores.device, dtype=scores.dtype)
    return local_mean, local_var


def _coerce_cluster_ids(
    cluster_ids: Any,
    index: Any,
    state: BVBlendEMAState,
    device: torch.device,
) -> torch.Tensor:
    if cluster_ids is None:
        return cluster_ids_from_index(index, state.num_clusters, device)
    if isinstance(cluster_ids, torch.Tensor):
        ids = cluster_ids.to(device=device, dtype=torch.long).view(-1)
    else:
        ids = torch.tensor(list(cluster_ids), device=device, dtype=torch.long).view(-1)
    if ids.numel() == 0:
        raise ValueError("cluster_ids must not be empty")
    if torch.any((ids < 0) | (ids >= state.num_clusters)):
        raise ValueError("cluster_ids must be in [0, num_clusters)")
    return ids


def _lookup_optional_field(container: Any, names: tuple[str, ...]) -> Any:
    if container is None:
        return None
    for name in names:
        if isinstance(container, dict) and name in container:
            return container[name]
        if hasattr(container, name):
            return getattr(container, name)
    return None


def _resolve_cluster_ids(cluster_ids: Any, non_tensor_batch: Any = None, batch: Any = None) -> Any:
    if cluster_ids is not None:
        return cluster_ids
    names = ("bv_blend_cluster_id", "bv_blend_cluster_ids", "cluster_id", "cluster_ids")
    from_non_tensor = _lookup_optional_field(non_tensor_batch, names)
    if from_non_tensor is not None:
        return from_non_tensor
    return _lookup_optional_field(batch, names)


@register_adv_est(AdvantageEstimator.GRPO)
def compute_grpo_outcome_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: Any,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
    config: Optional[Any] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        scores = token_level_rewards.sum(dim=-1)
        local_mean, local_var = _group_mean_var(scores, index)
        if norm_adv_by_std_in_grpo:
            scalars = (scores - local_mean) / (torch.sqrt(local_var) + epsilon)
        else:
            scalars = scores - local_mean
        advantages = scalars.unsqueeze(-1) * response_mask
    return advantages, advantages


@register_adv_est(AdvantageEstimator.BV_BLEND)
def compute_bv_blend_outcome_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: Any,
    ema_state: Optional[BVBlendEMAState] = None,
    cluster_ids: Any = None,
    config: Optional[Any] = None,
    update_state: Optional[bool] = None,
    non_tensor_batch: Any = None,
    batch: Any = None,
    **_: Any,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute BV-Blend outcome advantages and optionally update EMA state.

    Args:
        token_level_rewards: Reward tensor of shape (batch, response_length).
        response_mask: Completion-token mask with the same shape.
        index: Prompt uid/index used for prompt-local rollout groups.
        ema_state: Persistent BVBlendEMAState. If omitted, one is built from config.
        cluster_ids: Optional semantic cluster ID per trajectory. If omitted, a
            deterministic hash of index is used as a runnable fallback.
        config: Algorithm config object or dict.
        update_state: Whether to update ema_state after computing advantages.
            Defaults to config.bv_blend_update_state or True.
    """
    if token_level_rewards.shape != response_mask.shape:
        raise ValueError("token_level_rewards and response_mask must have the same shape")

    device = token_level_rewards.device
    if ema_state is None:
        ema_state = get_default_bv_blend_state(config, device=device)
    elif ema_state.device != device:
        ema_state.to(device)

    if update_state is None:
        update_state = bool(_config_get(config, "bv_blend_update_state", True))
    cluster_ids = _resolve_cluster_ids(cluster_ids, non_tensor_batch=non_tensor_batch, batch=batch)

    with torch.no_grad():
        scores = token_level_rewards.sum(dim=-1).to(dtype=ema_state.dtype)
        local_mean, local_var = _group_mean_var(scores, index)
        ids = _coerce_cluster_ids(cluster_ids, index, ema_state, device)
        if ids.numel() != scores.numel():
            raise ValueError("cluster_ids length must match batch size")

        seen = ema_state.seen[ids]
        hist_mean = ema_state.m1[ids]
        hist_var = torch.clamp(ema_state.m2[ids] - ema_state.m1[ids] * ema_state.m1[ids], min=0.0)
        sem = torch.sqrt(hist_var) / torch.sqrt(ema_state.n_eff[ids] + ema_state.delta_n)
        weights = torch.exp(-sem / ema_state.temperature)
        weights = torch.where(seen, weights, torch.zeros_like(weights))

        baseline = weights * hist_mean + (1.0 - weights) * local_mean
        scale_sq = weights * hist_var + (1.0 - weights) * local_var
        scale = torch.sqrt(torch.clamp(scale_sq, min=0.0))

        scalars = (scores - baseline) / (scale + ema_state.delta)
        advantages = scalars.to(dtype=token_level_rewards.dtype).unsqueeze(-1) * response_mask

        if update_state:
            ema_state.update_from_batch(ids, scores)

    return advantages, advantages


def _legacy_whiten(advantages: torch.Tensor) -> torch.Tensor:
    std = advantages.std(unbiased=False)
    if torch.isnan(std) or std < 1e-8:
        return advantages - advantages.mean()
    return (advantages - advantages.mean()) / (std + 1e-8)


def compute_advantage(
    advantages: torch.Tensor,
    values: torch.Tensor,
    returns: torch.Tensor,
    gamma: float,
    lam: float,
    adv_estimator: AdvantageEstimator | str,
    bv_blend_ema_state: Optional[BVBlendEMAState] = None,
    prompt_indices: Optional[Iterable[Any]] = None,
    advantage_normalization: bool = True,
    response_mask: Optional[torch.Tensor] = None,
    cluster_ids: Any = None,
    config: Optional[Any] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Backward-compatible helper used by this lightweight repository.

    Prefer compute_bv_blend_outcome_advantage for verl-style outcome rewards.
    """
    estimator = AdvantageEstimator.normalize(adv_estimator)
    if estimator == AdvantageEstimator.BV_BLEND:
        if prompt_indices is None:
            raise ValueError("prompt_indices is required for BV-Blend")
        if returns.dim() == 1 and response_mask is not None and response_mask.dim() == 2:
            scalar_rewards = returns.unsqueeze(-1)
            scalar_mask = torch.ones_like(scalar_rewards)
            scalar_advantages, _ = compute_bv_blend_outcome_advantage(
                token_level_rewards=scalar_rewards,
                response_mask=scalar_mask,
                index=prompt_indices,
                ema_state=bv_blend_ema_state,
                cluster_ids=cluster_ids,
                config=config,
            )
            token_advantages = scalar_advantages * response_mask
            return token_advantages, token_advantages

        rewards = returns if returns.dim() == 2 else returns.unsqueeze(-1)
        mask = torch.ones_like(rewards) if response_mask is None else response_mask
        advantages_out, returns_out = compute_bv_blend_outcome_advantage(
            token_level_rewards=rewards,
            response_mask=mask,
            index=prompt_indices,
            ema_state=bv_blend_ema_state,
            cluster_ids=cluster_ids,
            config=config,
        )
        if response_mask is not None and advantages_out.shape[-1] == 1 and response_mask.shape[-1] != 1:
            advantages_out = advantages_out * response_mask
            returns_out = advantages_out
        return advantages_out, returns_out

    if advantage_normalization:
        advantages = _legacy_whiten(advantages)
    return advantages, returns
