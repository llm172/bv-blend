# BV-Blend

This repository contains the official implementation of **BV-Blend: Uncertainty-Weighted Historical Baselines for Stable Critic-Free RL with Verifiable Rewards**, accepted by **ACL 2026 Findings**.

Authors: Yupeng Chang, Yuan Wu, and Yi Chang.

BV-Blend is a critic-free advantage estimator for RL with verifiable rewards (RLVR). It stabilizes GRPO-style training by blending prompt-local rollout statistics with semantic-cluster-conditioned historical reward moments, using a standard-error-of-the-mean (SEM) confidence weight.

## What Is Implemented

- **Paper-faithful BV-Blend advantage estimation**:
  - prompt-local reward mean and variance per rollout group;
  - cluster-conditioned EMA mean, second raw moment, and effective mass;
  - SEM confidence weight `w_k = exp(-SEM_hist(k) / T)`;
  - one final standardization with the blended baseline and blended scale.
- **Cold-start behavior from the paper**:
  - unseen clusters use pure prompt-local normalization for the current batch;
  - historical EMA state is initialized after the current advantages are computed.
- **verl-friendly API**:
- `compute_bv_blend_outcome_advantage(...)` follows verl's outcome-reward style;
- `compute_grpo_outcome_advantage(...)` is included for local comparison;
- `BVBlendEMAState.state_dict()` / `load_state_dict()` make checkpointing straightforward;
- a process-local default EMA cache preserves history when the function is called through verl's registry without an explicit state object.
- **Runnable fallback clustering**:
  - production training should pass semantic K-means cluster IDs;
  - if cluster IDs are absent, the implementation falls back to a deterministic hash of the prompt UID so the code remains runnable.

## Core Files

- `verl/trainer/ppo/core_algos.py`: BV-Blend EMA state, GRPO baseline, BV-Blend advantage computation.
- `verl/trainer/config/algorithm.py`: algorithm dataclass and BV-Blend hyperparameters.
- `verl/trainer/config/ppo_trainer.yaml`: default PPO/BV-Blend config.
- `run_onpolicy_drgrpo_wandb.sh`: example on-policy RLVR launch script.
- `scripts/build_bv_blend_clusters.py`: frozen-encoder K-means preprocessing for semantic prompt clusters.
- `requirements.txt`: minimal local requirements for the lightweight implementation and tests.

## Recommended Configuration

The defaults are set for sparse binary verifier rewards:

```yaml
algorithm:
  adv_estimator: bv_blend
  bv_blend_K: 1024
  bv_blend_gamma: 0.9
  bv_blend_T: 0.1
  bv_blend_N0: 8.0
  bv_blend_V_prior: 0.25
  bv_blend_delta_N: 1.0
  bv_blend_delta: 1e-8
  advantage_normalization: False
```

For the best expected results, precompute semantic cluster IDs with the same frozen prompt encoder and K-means codebook used by your training split, then feed those IDs into the trainer as `cluster_ids`, `cluster_id`, `bv_blend_cluster_ids`, or `bv_blend_cluster_id`. The deterministic UID hash fallback is only a safety path.

## Build Semantic Clusters

```bash
pip install -r requirements-clustering.txt

python scripts/build_bv_blend_clusters.py \
  --input ./data/train.parquet \
  --output ./data/train.with_bv_clusters.parquet \
  --prompt-column prompt \
  --encoder sentence-transformers/all-MiniLM-L6-v2 \
  --num-clusters 1024 \
  --codebook ./data/bv_blend_codebook.npz
```

Use the output table for training so the trainer can read `bv_blend_cluster_id`.

## Usage

```bash
pip install -r requirements.txt

python -m verl.trainer.main_ppo \
  --config-name=ppo_trainer \
  algorithm.adv_estimator=bv_blend \
  algorithm.bv_blend_K=1024 \
  algorithm.bv_blend_gamma=0.9 \
  algorithm.bv_blend_T=0.1 \
  algorithm.bv_blend_N0=8.0 \
  algorithm.bv_blend_V_prior=0.25 \
  algorithm.bv_blend_delta_N=1.0 \
  algorithm.bv_blend_delta=1e-8 \
  algorithm.advantage_normalization=False \
  data.train_files=./data/train.with_bv_clusters.parquet
```

## Requirements

- Python 3.10+
- PyTorch
- Hydra and OmegaConf for the lightweight local launcher
- A full verl environment with Ray, vLLM, Transformers, Accelerate, and wandb for distributed PPO training

## Direct API Example

```python
import torch
from verl.trainer.ppo.core_algos import (
    BVBlendEMAState,
    compute_bv_blend_outcome_advantage,
)

state = BVBlendEMAState(num_clusters=1024, gamma=0.9, temperature=0.1)

token_level_rewards = torch.tensor([
    [1.0, 0.0],
    [0.0, 0.0],
    [0.0, 0.0],
])
response_mask = torch.ones_like(token_level_rewards)
prompt_uid = ["p0", "p0", "p1"]
cluster_ids = torch.tensor([7, 7, 42])

advantages, returns = compute_bv_blend_outcome_advantage(
    token_level_rewards=token_level_rewards,
    response_mask=response_mask,
    index=prompt_uid,
    cluster_ids=cluster_ids,
    ema_state=state,
)
```

## Notes For Full verl Training

This repository keeps a lightweight verl-compatible implementation surface. In a full verl checkout, wire `compute_bv_blend_outcome_advantage` into the existing advantage-estimator registry and pass:

- `token_level_rewards`
- `response_mask`
- prompt UID/index for prompt-local grouping
- semantic cluster IDs for historical moments (`cluster_ids`, `cluster_id`, `bv_blend_cluster_ids`, or `bv_blend_cluster_id`)
- one persistent `BVBlendEMAState` per trainer run

The implementation computes advantages from the pre-update EMA state before mutating the EMA buffers. If your trainer recomputes advantages during multiple PPO epochs, set `update_state=False` and call `state.update_from_batch(cluster_ids, rewards)` once after the optimizer update.

## Citation

If this repository is helpful for your research, please cite:

```bibtex
@inproceedings{chang2026bv,
  title={BV-Blend: Uncertainty-Weighted Historical Baselines for Stable Critic-Free RL with Verifiable Rewards},
  author={Chang, Yupeng and Wu, Yuan and Chang, Yi},
  booktitle={Findings of the Association for Computational Linguistics: ACL 2026},
  pages={1706--1725},
  year={2026}
}
```

## License

This implementation is provided for research use.
