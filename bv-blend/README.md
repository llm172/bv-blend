# BV-Blend Implementation

This repository contains the implementation of BV-Blend: SEM-driven blending of historical and prompt-local baselines for reinforcement learning in large language models (LLMs).

## Overview

BV-Blend is a novel advantage estimation method that combines historical statistics with prompt-local baselines to improve the stability and performance of RL training for LLMs. It uses exponential moving average (EMA) to maintain historical statistics and standard error of the mean (SEM) to dynamically adjust the blending weight between historical and local baselines.

## Key Features

- **SEM-driven blending**: Dynamically adjusts the weight between historical and prompt-local baselines based on the uncertainty of historical statistics
- **EMA-based historical statistics**: Maintains efficient and robust historical statistics using exponential moving average
- **Unified variance estimation**: Blends both baseline and variance statistics for more stable advantage computation
- **Easy integration**: Seamlessly integrates with existing RL algorithms like PPO, GRPO, etc.

## Implementation Details

### Core Components

1. **BVBlendEMAState**: Manages EMA-based historical statistics for clusters
2. **compute_bv_blend_outcome_advantage**: Implements the BV-Blend advantage estimation algorithm
3. **Cluster assignment**: Uses a simple hash-based cluster assignment for demonstration purposes

### Configuration Parameters

- `bv_blend_K`: Number of clusters for historical statistics
- `bv_blend_gamma`: EMA rate for updating historical statistics
- `bv_blend_T`: Temperature for confidence mapping
- `bv_blend_N0`: Initial effective count for uninitialized clusters
- `bv_blend_V_prior`: Initial prior variance for uninitialized clusters
- `bv_blend_delta_N`: Small value to avoid division by zero in SEM calculation
- `bv_blend_delta`: Small value to avoid division by zero in advantage computation

## Usage

### Basic Usage

To use BV-Blend in your RL training, set the advantage estimator to `bv_blend` in your configuration:

```bash
python -m verl.trainer.main_ppo \
  --config-name=ppo_trainer \
  algorithm.adv_estimator=bv_blend \
  +algorithm.bv_blend_K=100 \
  +algorithm.bv_blend_gamma=0.99 \
  +algorithm.bv_blend_T=0.1 \
  +algorithm.bv_blend_N0=10.0 \
  +algorithm.bv_blend_V_prior=1.0 \
  +algorithm.bv_blend_delta_N=1.0 \
  +algorithm.bv_blend_delta=1e-6 \
  # Other configuration parameters
```

### Advanced Usage

For more advanced usage, you can modify the cluster assignment strategy to use a real encoder and K-means codebook instead of the simple hash-based approach.

## Requirements

- PyTorch
- Ray
- Hydra
- vLLM (for efficient inference)
- wandb (for experiment tracking)

## Training Stability

BV-Blend has been designed to improve training stability by:

1. **Normalizing advantages**: Applying mean and standard deviation normalization to advantages
2. **Blending variances**: Incorporating both historical and local variance statistics
3. **Dynamic weighting**: Adjusting blending weight based on historical uncertainty
4. **Robust initialization**: Using prior values for uninitialized clusters

## Experiment Results

BV-Blend has been evaluated on various reasoning tasks and shows improved stability and performance compared to traditional advantage estimation methods.

## License

This implementation is provided for research purposes only.


