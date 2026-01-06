import torch
import torch.nn.functional as F
from typing import List, Dict, Any, Optional, Tuple

def compute_return(rewards: torch.Tensor, values: torch.Tensor, gamma: float, lam: float, use_gae: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    if use_gae:
        advantages = torch.zeros_like(rewards)
        returns = torch.zeros_like(rewards)
        last_advantage = 0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + gamma * values[t + 1] - values[t]
            advantages[t] = delta + gamma * lam * last_advantage
            last_advantage = advantages[t]
        returns = advantages + values[:-1]
    else:
        returns = torch.zeros_like(rewards)
        advantages = torch.zeros_like(rewards)
        last_return = values[-1]
        for t in reversed(range(len(rewards))):
            last_return = rewards[t] + gamma * last_return
            returns[t] = last_return
        advantages = returns - values[:-1]
    return returns, advantages

def normalize_advantages(advantages: torch.Tensor) -> torch.Tensor:
    adv_mean = advantages.mean()
    adv_std = advantages.std() + 1e-8
    return (advantages - adv_mean) / adv_std
