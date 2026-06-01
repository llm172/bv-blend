import torch
import torch.nn.functional as F

def group_mean_std(x: torch.Tensor, groups: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    groups = groups.to(device=device)
    x = x.to(device=device)
    unique_groups, group_indices = torch.unique(groups, return_inverse=True)
    group_counts = torch.bincount(group_indices)
    group_sums = torch.zeros(len(unique_groups), x.size(1), device=device)
    group_sums.index_add_(0, group_indices, x)
    group_means = group_sums / group_counts.unsqueeze(1)
    group_vars = torch.zeros(len(unique_groups), x.size(1), device=device)
    group_vars.index_add_(0, group_indices, (x - group_means[group_indices]) ** 2)
    group_stds = torch.sqrt(group_vars / group_counts.unsqueeze(1) + 1e-8)
    return group_means[group_indices], group_stds[group_indices]
