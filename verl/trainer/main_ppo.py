import argparse
import os
from hydra import compose, initialize_config_dir

from verl.trainer.ppo.ray_trainer import PPOTrainer

def main():
    parser = argparse.ArgumentParser(description="Run PPO training with BV-Blend")
    parser.add_argument("--config-name", type=str, default="ppo_trainer", help="Config name")
    parser.add_argument("--config-path", type=str, default="verl/trainer/config", help="Config path")
    
    # Parse command line arguments
    args, overrides = parser.parse_known_args()
    
    config_dir = args.config_path
    if not os.path.isabs(config_dir):
        config_dir = os.path.abspath(config_dir)

    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name=args.config_name, overrides=overrides)

    trainer = PPOTrainer(cfg)
    trainer.train()

if __name__ == "__main__":
    main()
