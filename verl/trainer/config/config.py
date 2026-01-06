from dataclasses import dataclass
from typing import Optional, List, Dict, Any

@dataclass
class DataConfig:
    train_files: List[str]
    val_files: List[str]
    train_batch_size: int
    val_batch_size: int
    max_prompt_length: int
    max_response_length: int
    truncation: str
    shuffle: bool

@dataclass
class TrainerConfig:
    nnodes: int
    n_gpus_per_node: int
    total_epochs: int
    project_name: str
    experiment_name: str
    logger: List[str]
    val_before_train: bool

@dataclass
class ModelConfig:
    path: str

@dataclass
class OptimConfig:
    lr: float

@dataclass
class ActorConfig:
    optim: OptimConfig
    use_kl_loss: bool
    kl_loss_coef: float
    kl_loss_type: str
    entropy_coeff: float
    ppo_mini_batch_size: int
    ppo_micro_batch_size_per_gpu: int

@dataclass
class RolloutConfig:
    name: str
    tensor_model_parallel_size: int
    gpu_memory_utilization: float
    n: int
    temperature: float
    log_prob_micro_batch_size_per_gpu: int

@dataclass
class RefConfig:
    log_prob_micro_batch_size_per_gpu: int

@dataclass
class ActorRolloutRefConfig:
    actor: ActorConfig
    rollout: RolloutConfig
    ref: RefConfig
    model: ModelConfig

@dataclass
class PPOConfig:
    data: DataConfig
    trainer: TrainerConfig
    algorithm: Any
    actor_rollout_ref: ActorRolloutRefConfig
