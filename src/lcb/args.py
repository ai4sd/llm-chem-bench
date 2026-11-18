from dataclasses import dataclass, field
from typing import Dict, Optional

from trl import GRPOConfig, SFTConfig


# Subclass SFTConfig -> Works with both HF and SFT Trainer
@dataclass
class NTLTrainingArguments(SFTConfig):
    """Additional training arguments for NTLTrainer."""

    # Data arguments
    data_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to data folder. If None will look at current dir"},
    )
    train_fname: str = field(
        default="train.jsonl",
        metadata={
            "help": "Name of the file with the training data. Defaults to train.jsonl"
        },
    )
    eval_fname: str = field(
        default="eval.jsonl",
        metadata={
            "help": "Name of the file with the evaluation data. Defaults to eval.jsonl"
        },
    )
    test_fname: str = field(
        default="test.jsonl",
        metadata={
            "help": "Name of the file with the test data. Defaults to test.jsonl"
        },
    )
    train_subsample: float = field(
        default=1.0,
        metadata={
            "help": "Subsampling of the train dataset, either float between 0 and 1 for fraction of dataset or int for specifying n samples. Defaults to 1.0 -> Full dataset is used."
        },
    )
    specialised_datasets: list[str] = field(
        default_factory=list,
        metadata={
            "help": "Names (folder/parquet stems) of datasets to keep whole (subsample 1.0), ignoring train_subsample. Use to adapt on a specialised task while only downsampling the main data. Defaults to none."
        },
    )
    eval_subsample: float = field(
        default=1.0,
        metadata={
            "help": "Subsampling of the eval dataset, either float between 0 and 1 for fraction of dataset or int for specifying n samples. Defaults to 1.0 -> Full dataset is used."
        },
    )
    test_subsample: float = field(
        default=1.0,
        metadata={
            "help": "Subsampling of the test dataset, either float between 0 and 1 for fraction of dataset or int for specifying n samples. Defaults to 1.0 -> Full dataset is used."
        },
    )
    max_length: Optional[int] = field(
        default=None,
        metadata={
            "help": "The maximum size of the sequence of tokens passed through the model."
        },
    )
    truncation: bool = field(
        default=True,
        metadata={
            "help": "Whether to truncate sequences that exceed the model's max length or a custom-defined max length."
        },
    )
    augment_smiles: bool = field(
        default=False,
        metadata={
            "help": "Whether to apply augmentation to SMILES strings in the source sequence."
        },
    )
    remove_unused_columns: bool = False

    # Loss arguments
    prompt_loss_value: float = field(
        default=0.1,
        metadata={
            "help": "The loss mask value to scale loss on the prompt (source) tokens with. Defaults to 0.1."
        },
    )
    ntl_weight: float = field(
        default=0.3,
        metadata={"help": "Parameter for Number Token Loss"},
    )
    ntl_type: str = field(
        default="ntl",
        metadata={
            "help": "String indicating which NTL class to use. Options: ntl, ntl-mse, nl-ntl."
        },
    )
    ntl_squash: Optional[float] = field(
        default=None,
        metadata={"help": "Squashing factor for the NTL"},
    )
    scale_with_order: bool = field(
        default=False,
        metadata={
            "help": "Whether to scale the number-level loss using the number of digits in number. Defaults to False."
        },
    )
    use_logit_weight: bool = field(
        default=False,
        metadata={
            "help": "Whether to scale the NTL using the logit weight on number tokens. Defaults to False."
        },
    )

    # Trainer arguments
    trainer_class: str = field(
        default="hf_trainer",
        metadata={"help": "Which trainer to use. Choose from hf_trainer, sft_trainer."},
    )
    evaluate_first: bool = field(
        default=False,
        metadata={"help": "Run evaluation before starting training."},
    )
    use_chat_format: bool = field(
        default=False,
        metadata={
            "help": "Whether to use apply the chat template when training with the SFT trainer or not."
        },
    )
    ### generation_config arguments copied from transformers
    # Metadata updated to reflect use in this codebase
    predict_with_generate: bool = field(
        default=False,
        metadata={"help": "Whether to generate during evaluation."},
    )

    # Misc
    cpu_cores: int = field(
        default=8,
        metadata={"help": "Number of CPU cores to use. Defaults to 8."},
    )
    seed: int = field(default=3245, metadata={"help": "Default seed."})


@dataclass
class GRPOConfigArguments(GRPOConfig):
    """Additional training arguments for GRPOTrainer."""

    # Data arguments
    data_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to data folder. If None will look at current dir"},
    )
    train_fname: str = field(
        default="train.jsonl",
        metadata={
            "help": "Name of the file with the training data. Defaults to train.jsonl"
        },
    )
    eval_fname: str = field(
        default="eval.jsonl",
        metadata={
            "help": "Name of the file with the evaluation data. Defaults to eval.jsonl"
        },
    )
    test_fname: str = field(
        default="test.jsonl",
        metadata={
            "help": "Name of the file with the test data. Defaults to test.jsonl"
        },
    )
    train_subsample: float = field(
        default=1.0,
        metadata={
            "help": "Subsampling of the train dataset, either float between 0 and 1 for fraction of dataset or int for specifying n samples. Defaults to 1.0 -> Full dataset is used."
        },
    )
    dataset_weights: Optional[Dict[str, float]] = field(
        default_factory=dict,
        metadata={
            "help": "Per-dataset duplication factor for one epoch, keyed by file/folder stem "
            "(e.g. rxn_retro_train). Applied after train_subsample. A weight of 2.0 duplicates "
            "the dataset twice, 0.5 keeps half, 2.5 keeps two full copies plus a random 50%. "
            "Datasets not listed default to 1.0. Set num_train_epochs=1 and use these to control "
            "the mix. Only settable via a YAML/JSON config, not the CLI."
        },
    )
    eval_subsample: float = field(
        default=1.0,
        metadata={
            "help": "Subsampling of the eval dataset, either float between 0 and 1 for fraction of dataset or int for specifying n samples. Defaults to 1.0 -> Full dataset is used."
        },
    )
    test_subsample: float = field(
        default=1.0,
        metadata={
            "help": "Subsampling of the test dataset, either float between 0 and 1 for fraction of dataset or int for specifying n samples. Defaults to 1.0 -> Full dataset is used."
        },
    )
    truncation: bool = field(
        default=True,
        metadata={
            "help": "Whether to truncate sequences that exceed the model's max length or a custom-defined max length."
        },
    )
    augment_smiles: bool = field(
        default=False,
        metadata={
            "help": "Whether to apply augmentation to SMILES strings in the source sequence."
        },
    )
    remove_unused_columns: bool = False

    # # Loss arguments
    loss_type: str = field(
        default="dapo",
        metadata={
            "help": "The loss for the GRPO training, other options are: dr_grpo, grpo, bnpo."
        },
    )
    beta: float = field(
        default=0.1,
        metadata={
            "help": "The coefficient for the KL-Divergence in the loss calculation."
        },
    )
    epsilon: float = field(
        default=0.2, metadata={"help": "The clipping value for the policy update."}
    )

    # #VLLM setup args
    use_vllm: bool = field(default=False)
    vllm_mode: str = field(
        default="colocate",  # server, colocate
        metadata={"help": "The vllm server mode."},
    )
    vllm_server_base_url: str = field(default=None)
    vllm_model_impl: str = field(default="vllm")
    vllm_server_host: str = field(default="0.0.0.0")
    vllm_server_port: int = field(default=8000)
    vllm_server_timeout: int = field(default=240)
    vllm_gpu_memory_utilization: float = field(default=0.3)

    enable_thinking: bool = field(
        default=True,
        metadata={
            "help": "Passed to the chat template at generation time (chat_template_kwargs). "
            "MQC prompts say 'think step by step', so this leaves the <think> block open "
            "for the policy to reason before answering."
        },
    )

    # # Processing arguments
    max_completion_length: int = field(
        default=4096, metadata={"help": "The maximum completion length."}
    )
    generation_batch_size: int = field(
        default=None, metadata={"help": "Batch size to use for generation."}
    )
    predict_with_generate: bool = False
    per_device_train_batch_size: int = field(
        default=2,
        metadata={
            "help": "Make sure that num_processes x per_device_train_batch_size x gradient_accumulation_steps % num_generations == 0."
        },
    )
    per_device_eval_batch_size: int = field(
        default=1, metadata={"help": "Number of samples per evaluation step."}
    )
    gradient_accumulation_steps: int = field(
        default=1,
        metadata={
            "help": "Make sure that num_processes x per_device_train_batch_size x gradient_accumulation_steps % num_generations == 0."
        },
    )
    num_generations: int = field(
        default=8,
        metadata={
            "help": "The number of completions to be generated and scored per prompt."
        },
    )
    learning_rate: float = field(
        default=0.00001,
        metadata={"help": "The learning rate used to update the policy."},
    )
    repetition_penalty: int = field(default=1.0)
    num_iterations: int = field(
        default=1,
        metadata={
            "help": "The number of iterations in the current batch after the policy update."
        },
    )
    use_protein_binding: bool = field(
        default=False,
        metadata={"help": "Whether binding tasks are in the dataset mix"},
    )
    protein_binding_model: str = field(
        default=None,
        metadata={"help": "Path to model used for protein ligand binding prediction"},
    )
    protein_database: str = field(
        default=None,
        metadata={
            "help": "Path to the dataset in order to check novelty of generated molecules"
        },
    )
    synthesizability_model: str = field(
        default=None,
        metadata={"help": "Path to model used for synthesizeability prediction"},
    )
    synthesizability_threshold: float = field(
        default=2.5, metadata={"help": "Threshold for synthesizeability score"}
    )
    forward_proxy_model_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to the frozen T5 forward proxy used by the retro GRPO reward. "
            "The released runs used the 15M checkpoint here; the 60M one is used "
            "for evaluation (--forward-model-path). Both are published; see the "
            "README asset table."
        },
    )
    forward_proxy_num_beams: int = field(
        default=1,
        metadata={"help": "num_beams for forward proxy during GRPO reward"},
    )
    forward_proxy_max_input_length: int = field(
        default=256,
        metadata={"help": "Max tokenizer input length for forward proxy"},
    )
    forward_proxy_max_target_length: int = field(
        default=256,
        metadata={"help": "Max generate length for forward proxy"},
    )
    nmr_hose_db_path: str = field(
        default=None,
        metadata={
            "help": "Path to trained HOSE-code predictor DB (.pkl/.parquet) for the nmr_eval GRPO reward"
        },
    )
    nmr_reward: str = field(
        default="nmr",
        metadata={
            "help": "Which reward to use for the nmr_eval task. Options: 'nmr' "
            "(HOSE-code spectral-consistency reward, default; requires nmr_hose_db_path), "
            "or 'smiles_similarity' (ablation: plain fingerprint similarity between the "
            "predicted and true SMILES, ignores the spectrum)."
        },
    )
    use_route_diversity_retro_reward: bool = field(
        default=False,
        metadata={
            "help": "Use the route-diversity retro reward (canonical round-trip correctness "
            "+ rxnmapper reaction-centre route diversity bonus, lcb.modelling.reward_retro_route_diversity) "
            "instead of the default round-trip similarity retro reward. Requires the optional "
            "rxnmapper package."
        },
    )
    forward_reward: str = field(
        default="smiles_similarity",
        metadata={
            "help": "Which reward to use for the forward_eval task. Options: "
            "'smiles_similarity' (standard fingerprint similarity between predicted and true "
            "product, default), or 'reaction_center' (RXNMapper atom-mapped reaction-centre F1; "
            "requires the optional rxnmapper package)."
        },
    )
    completions_log_steps: int = field(
        default=5,
        metadata={
            "help": "Log all rollouts of one prompt to completions.jsonl every N training steps"
        },
    )
    # Trainer arguments
    n_nodes: int = field(
        default=1,
        metadata={
            "help": "The number of nodes to use for training. The number of GPUs is 4 times this."
        },
    )
    trainer_class: str = field(
        default="grpo_trainer",
        metadata={
            "help": "Which trainer to use. Choose from hf_trainer, sft_trainer and grpo_trainer."
        },
    )
    evaluate_first: bool = field(
        default=False,
        metadata={"help": "Run evaluation before starting training."},
    )
    use_chat_format: bool = field(
        default=False,
        metadata={
            "help": "Whether to use apply the chat template when training with the SFT trainer or not."
        },
    )
    use_liger_kernel: bool = field(
        default=True, metadata={"help": "Whether to use the Liger kernel or not."}
    )

    # Logging and saving checkpoints
    logging_steps: int = field(
        default=1,
        metadata={"help": {"This argument controls the frequency of the logging."}},
    )
    log_completions: bool = field(
        default=False,
        metadata={"help": "Whether to log the generated completions or not."},
    )
    output_dir: str = field(default="run")
    save_steps: int = field(default=1000)
    save_safe_tensors: bool = field(default=True)
    save_strategy: bool = field(default="steps")
    save_total_limit: int = field(default=3)

    # Misc
    cpu_cores: int = field(
        default=8,
        metadata={"help": "Number of CPU cores to use. Defaults to 8."},
    )
    seed: int = field(default=3245, metadata={"help": "Default seed."})


@dataclass
class ModelArguments:
    """
    Arguments pertaining to which model/config/tokenizer to use.
    """

    model_name_or_path: str = field(
        metadata={
            "help": "Path to pretrained model or model identifier from huggingface.co/models"
        }
    )
    attn_implementation: Optional[str] = field(
        default=None,
        metadata={
            "help": "Optional argument to define which attention mechanism to use."
        },
    )
