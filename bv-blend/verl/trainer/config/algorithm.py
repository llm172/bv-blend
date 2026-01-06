from dataclasses import dataclass, field
from typing import Optional

@dataclass
class KLControlConfig:
    type: str = "fixed"
    kl_coef: float = 0.001
    horizon: int = 10000
    target_kl: float = 0.1

@dataclass
class PPOConfig:
    clip_range: float = 0.2
    clip_range_vf: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5

@dataclass
class RolloutCorrectionConfig:
    enable: bool = False
    alpha: float = 0.1

@dataclass
class AlgoConfig:
    gamma: float = 1.0
    lam: float = 1.0
    adv_estimator: str = "gae"
    norm_adv_by_std_in_grpo: bool = True
    use_kl_in_reward: bool = False
    kl_penalty: str = "kl"
    kl_ctrl: KLControlConfig = field(default_factory=KLControlConfig)
    use_pf_ppo: bool = False
    pf_ppo: dict = field(default_factory=lambda: {
        "reweight_method": "pow",
        "weight_pow": 2.0
    })
    bv_blend_window_size: int = 100
    bv_blend_num_prompts: int = 10000
    advantage_normalization: bool = True
