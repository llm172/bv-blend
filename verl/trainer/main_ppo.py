import argparse
import os
import sys
import torch
from hydra import compose, initialize
from omegaconf import OmegaConf

from verl.trainer.ppo.ray_trainer import PPOTrainer
from verl.trainer.config.algorithm import AlgoConfig

def main():
    parser = argparse.ArgumentParser(description="Run PPO training with BV-Blend")
    parser.add_argument("--config-name", type=str, default="ppo_trainer", help="Config name")
    parser.add_argument("--config-path", type=str, default="verl/trainer/config", help="Config path")
    
    # Parse command line arguments
    args, overrides = parser.parse_known_args()
    
    # Initialize Hydra and compose config
    with initialize(version_base=None, config_path=args.config_path):
        cfg = compose(config_name=args.config_name, overrides=overrides)
    
    # Convert config to dataclass
    algo_config = OmegaConf.to_object(cfg.algorithm)
    
    # Initialize trainer
    trainer = PPOTrainer(cfg)
    
    # Start training
    trainer.train()

if __name__ == "__main__":
    main()
