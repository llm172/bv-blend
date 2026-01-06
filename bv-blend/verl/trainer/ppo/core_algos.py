import enum
import torch
import torch.nn.functional as F
from typing import List, Dict, Any, Optional, Tuple

class AdvantageEstimator(enum.Enum):
    GAE = "gae"
    GRPO = "grpo"
    BV_BLEND = "bv_blend"

class BVBlendEMAState:
    def __init__(self, num_prompts: int, window_size: int, device: torch.device):
        self.num_prompts = num_prompts
        self.window_size = window_size
        self.device = device
        self.prompt_returns = torch.zeros(num_prompts, window_size, device=device)
        self.prompt_counts = torch.zeros(num_prompts, dtype=torch.int, device=device)
    
    def update(self, prompt_indices: torch.Tensor, returns: torch.Tensor):
        for i, (prompt_idx, ret) in enumerate(zip(prompt_indices, returns)):
            prompt_idx = int(prompt_idx.item())
            if prompt_idx < self.num_prompts:
                idx = self.prompt_counts[prompt_idx] % self.window_size
                self.prompt_returns[prompt_idx, idx] = ret
                self.prompt_counts[prompt_idx] += 1
    
    def get_stats(self, prompt_indices: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        means = torch.zeros(len(prompt_indices), device=self.device)
        stds = torch.zeros(len(prompt_indices), device=self.device)
        
        for i, prompt_idx in enumerate(prompt_indices):
            prompt_idx = int(prompt_idx.item())
            if prompt_idx < self.num_prompts:
                count = min(self.prompt_counts[prompt_idx], self.window_size)
                if count > 0:
                    values = self.prompt_returns[prompt_idx, :count]
                    means[i] = values.mean()
                    if count > 1:
                        stds[i] = values.std(unbiased=True)
                    else:
                        stds[i] = 0.0
                else:
                    means[i] = 0.0
                    stds[i] = 0.0
            else:
                means[i] = 0.0
                stds[i] = 0.0
        
        return means, stds

def compute_bv_blend_outcome_advantage(values: torch.Tensor, returns: torch.Tensor, gamma: float, lam: float, bv_blend_ema_state: BVBlendEMAState, prompt_indices: torch.Tensor, advantage_normalization: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    advantages = returns - values
    
    if advantage_normalization:
        adv_mean = advantages.mean()
        adv_std = advantages.std() + 1e-8
        advantages = (advantages - adv_mean) / adv_std
    
    return advantages, returns

def compute_advantage(advantages: torch.Tensor, values: torch.Tensor, returns: torch.Tensor, gamma: float, lam: float, adv_estimator: AdvantageEstimator, bv_blend_ema_state: Optional[BVBlendEMAState] = None, prompt_indices: Optional[torch.Tensor] = None, advantage_normalization: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    if adv_estimator == AdvantageEstimator.BV_BLEND and bv_blend_ema_state is not None and prompt_indices is not None:
        return compute_bv_blend_outcome_advantage(values, returns, gamma, lam, bv_blend_ema_state, prompt_indices, advantage_normalization)
    else:
        if advantage_normalization:
            adv_mean = advantages.mean()
            adv_std = advantages.std() + 1e-8
            advantages = (advantages - adv_mean) / adv_std
        return advantages, returns
