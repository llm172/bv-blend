import torch
from verl.trainer.ppo.core_algos import AdvantageEstimator, build_bv_blend_state, compute_advantage
from verl.trainer.config.algorithm import AlgoConfig

class PPOTrainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.algorithm_config = cfg.algorithm
        self.trainer_config = cfg.trainer
        self.bv_blend_ema_state = None
        
    def train(self):
        print("Starting PPO training with BV-Blend...")
        print(f"Advantage Estimator: {self.algorithm_config.adv_estimator}")
        
        if AdvantageEstimator.normalize(self.algorithm_config.adv_estimator) == AdvantageEstimator.BV_BLEND:
            self.bv_blend_ema_state = build_bv_blend_state(self.algorithm_config)
            print("Using BV-Blend advantage estimator")
            print(f"BV-Blend clusters: {self.algorithm_config.bv_blend_K}")
            print(f"BV-Blend EMA gamma: {self.algorithm_config.bv_blend_gamma}")
            print(f"BV-Blend SEM temperature: {self.algorithm_config.bv_blend_T}")
            print("Pass semantic cluster IDs as cluster_ids/bv_blend_cluster_id for full paper-faithful training.")
        
        print("Trainer bootstrap completed. Integrate this package with a full verl runtime to launch distributed PPO.")

def compute_advantages(
    values,
    returns,
    gamma,
    lam,
    adv_estimator,
    bv_blend_ema_state=None,
    prompt_indices=None,
    advantage_normalization=True,
    response_mask=None,
    cluster_ids=None,
    config=None,
):
    estimator = AdvantageEstimator.normalize(adv_estimator)
    if estimator == AdvantageEstimator.BV_BLEND:
        advantages = returns - values
        return compute_advantage(
            advantages,
            values,
            returns,
            gamma,
            lam,
            estimator,
            bv_blend_ema_state,
            prompt_indices,
            advantage_normalization,
            response_mask=response_mask,
            cluster_ids=cluster_ids,
            config=config,
        )
    else:
        advantages = returns - values
        return compute_advantage(advantages, values, returns, gamma, lam, estimator, None, None, advantage_normalization)
