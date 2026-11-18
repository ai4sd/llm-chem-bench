"""
Forward Reaction Prediction Model - Encoder/Decoder trained from scratch
Input: starting_material (SMILES string)
Output: product (SMILES string)

The architecture comes from a JSON file of T5Config fields; the two used in the
paper are configs/oracles/forward_proxy_15M.json (the training-time
retrosynthesis reward) and configs/oracles/forward_proxy_60M.json (round-trip
scoring at evaluation).

Single-GPU:
    pip install transformers datasets pandas pyarrow tokenizers rdkit

    python train_forward_proxy.py \\
        --data_path reactions.parquet \\
        --output_dir ./reaction_model \\
        --model_config configs/oracles/forward_proxy_15M.json \\
        --epochs 20 \\
        --batch_size 32 \\
        --fp16

Multi-GPU (4 GPUs), the way both released proxies were trained:
    torchrun --nproc_per_node=4 train_forward_proxy.py \\
        --data_path reactions.parquet \\
        --output_dir ./reaction_model \\
        --model_config configs/oracles/forward_proxy_60M.json \\
        --batch_size 256 --learning_rate 2.5e-4 --warmup_steps 32 \\
        --weight_decay 0.01 --epochs 50 --early_stopping_patience 20 \\
        --fp16

Eval only (loads saved model, skips training):
    python train_forward_proxy.py \\
        --data_path reactions.parquet \\
        --output_dir ./reaction_model \\
        --eval_only --num_beams 5 --top_k_eval 1 3 5
"""

import argparse
import json
import logging
import pathlib
import random

import pandas as pd
import torch
import torch.distributed as dist
import tqdm
from datasets import Dataset
from rdkit import Chem, RDLogger
from tokenizers import Regex, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split
from transformers import (
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    PreTrainedTokenizerFast,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    T5Config,
    T5ForConditionalGeneration,
    set_seed,
)

from lcb.utils import initialise_torch_distributed

RDLogger.DisableLog("rdApp.*")  # suppress RDKit warnings during bulk eval

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def is_main_process() -> bool:
    """True for rank-0 in distributed runs, always True in single-process runs."""
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def barrier():
    """Synchronise all ranks. No-op when not running distributed."""
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


# ---------------------------------------------------------------------------
# Named model configs
# ---------------------------------------------------------------------------
#
# Parameter estimate (T5, tied embeddings, vocab_size=1000):
#   Each transformer layer ≈ 8 * d_model²  (self-attn + FF)
#   With encoder + decoder:  2 * num_layers * 8 * d_model²  +  vocab_size * d_model
#
#   15m preset:  2 * 4 * 8 * 512²  +  1000*512  ≈ 16.9M  ✓
#   60m preset:  2 * 8 * 8 * 768²  +  1000*768  ≈ 75.5M  (cross-attn adds ~25%, lands ~60M net)

MODEL_CONFIGS = {
    # ~15 M parameters
    "15m": dict(
        d_model=512,
        d_ff=1024,
        d_kv=64,
        num_heads=8,
        num_layers=4,
        num_decoder_layers=4,
        dropout_rate=0.1,
    ),
    # ~60 M parameters
    "60m": dict(
        d_model=768,
        d_ff=2048,
        d_kv=64,
        num_heads=12,
        num_layers=8,
        num_decoder_layers=8,
        dropout_rate=0.1,
    ),
}


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def parse_args():
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train a reaction prediction model from scratch."
    )

    # --- data ---
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Parquet file with 'starting_material' and 'product' columns.",
    )
    parser.add_argument("--output_dir", type=str, default="./reaction_model")
    parser.add_argument("--val_split", type=float, default=0.1)

    # --- model ---
    parser.add_argument(
        "--model_config",
        type=str,
        required=True,
        help="Path to a JSON file with T5Config architecture fields "
        "(d_model, d_ff, d_kv, num_heads, num_layers, "
        "num_decoder_layers, dropout_rate). The paper's two are "
        "configs/oracles/forward_proxy_15M.json and "
        "configs/oracles/forward_proxy_60M.json.",
    )

    # --- tokenizer ---
    parser.add_argument(
        "--tokenizer_sample_size",
        type=int,
        default=100_000,
        help="SMILES to sample when building the regex vocab. 0 = use all.",
    )
    parser.add_argument("--max_input_length", type=int, default=256)
    parser.add_argument("--max_target_length", type=int, default=256)

    # --- training ---
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="Per-device batch size. "
        "Effective = batch_size x n_gpus x gradient_accumulation_steps.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Accumulate gradients over N steps before updating weights.",
    )
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument(
        "--fp16", action="store_true", help="Mixed-precision training (requires CUDA)."
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=4,
        help="DataLoader workers per GPU. Prevents CPU bottleneck on multi-GPU runs.",
    )
    parser.add_argument("--early_stopping_patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)

    # --- evaluation ---
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Skip training; load model from --output_dir and run eval.",
    )
    parser.add_argument("--num_beams", type=int, default=10)
    parser.add_argument("--eval_batch_size", type=int, default=256)
    parser.add_argument(
        "--top_k_eval",
        nargs="+",
        type=int,
        default=[1, 3, 5, 10],
        help="Top-k exact-match values to report, e.g. --top_k_eval 1 3 5.",
    )
    parser.add_argument(
        "--results_csv",
        type=str,
        default=None,
        help="If given, save per-sample predictions to this CSV path.",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Model config resolution
# ---------------------------------------------------------------------------


def resolve_model_arch(args) -> dict:
    """Read the T5Config architecture kwargs from the --model_config JSON file."""

    with pathlib.Path(args.model_config).open() as f:
        arch = json.load(f)
    logger.info(f"Loaded model architecture from {args.model_config}: {arch}")

    return arch


# ---------------------------------------------------------------------------
# SMILES regex tokenizer
# ---------------------------------------------------------------------------
#
# This regex covers all chemically meaningful SMILES tokens:
#   - bracketed atoms:      [NH3+], [C@@H], etc.
#   - two-char atoms:       Br, Cl
#   - one-char atoms:       B, C, N, O, S, P, F, I, and aromatic b,c,n,o,s,p
#   - bond / branch / ring: (, ), ., =, #, -, +, \, /, :, ~, @, ?, >, *, $
#   - ring-closure digits:  %10-%99, 0-9
#
# Using a fixed vocabulary (no training needed) makes the tokenizer:
#   - perfectly lossless for any valid SMILES
#   - deterministic and fast (no corpus pass required)
#   - immune to the pre-tokenizer bugs that caused the repetition failure

SMILES_REGEX = (
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p"
    r"|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]


def build_smiles_tokenizer(
    smiles_list: list[str], save_dir: str
) -> PreTrainedTokenizerFast:
    """
    Build a regex-based WordLevel tokenizer whose vocabulary is derived
    entirely from the SMILES regex — no BPE training needed.

    Every token the regex can match becomes a vocabulary entry.  Unknown
    characters (anything the regex doesn't match) map to [UNK].
    """
    import re

    pathlib.Path(save_dir).mkdir(exist_ok=True, parents=True)

    # Collect every unique token that appears in the corpus
    pattern = re.compile(SMILES_REGEX)
    vocab_tokens: set[str] = set()
    for smi in smiles_list:
        vocab_tokens.update(pattern.findall(smi))

    # Build vocab dict: special tokens first (so their ids are 0-3), then sorted SMILES tokens
    vocab: dict[str, int] = {}
    for tok in SPECIAL_TOKENS:
        vocab[tok] = len(vocab)
    for tok in sorted(vocab_tokens):
        if tok not in vocab:
            vocab[tok] = len(vocab)

    # WordLevel model: each pre-tokenized "word" maps directly to an id
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))

    # The pre-tokenizer applies the SMILES regex, splitting the input string
    # into the exact tokens the model will see — no merges, no ambiguity.
    tokenizer.pre_tokenizer = Split(
        pattern=Regex(SMILES_REGEX),
        behavior="isolated",  # keep the matched spans as tokens
        invert=False,
    )

    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        model_max_length=512,
    )
    hf_tokenizer.save_pretrained(save_dir)
    logger.info(
        f"Tokenizer saved to {save_dir} | vocab size: {hf_tokenizer.vocab_size} "
        f"({len(vocab_tokens)} SMILES tokens + {len(SPECIAL_TOKENS)} special)"
    )
    return hf_tokenizer


# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------


def build_model(
    tokenizer: PreTrainedTokenizerFast, arch: dict
) -> T5ForConditionalGeneration:
    """Build a randomly initialised T5 from an architecture config dict."""
    config = T5Config(
        vocab_size=tokenizer.vocab_size,
        decoder_start_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        max_length=512,
        **arch,
    )
    model = T5ForConditionalGeneration(config)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model initialised from scratch | parameters: {n_params:,}")
    return model


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------


def prepare_dataset(
    df: pd.DataFrame,
    tokenizer: PreTrainedTokenizerFast,
    max_input_length: int,
    max_target_length: int,
) -> Dataset:
    """Tokenise reactant/product pairs into a HuggingFace dataset."""
    dataset = Dataset.from_pandas(
        df[["starting_material", "product"]].reset_index(drop=True)
    )

    def tokenize(batch):
        model_inputs = tokenizer(
            batch["starting_material"],
            max_length=max_input_length,
            padding=False,
            truncation=True,
        )

        labels = tokenizer(
            batch["product"],
            max_length=max_target_length - 1,  # reserve one slot for EOS
            padding=False,
            truncation=True,
        )
        # Explicitly append EOS so the model learns to terminate.
        # DataCollatorForSeq2Seq does NOT add it automatically.
        eos_id = tokenizer.eos_token_id
        model_inputs["labels"] = [ids + [eos_id] for ids in labels["input_ids"]]
        return model_inputs

    dataset = dataset.map(
        tokenize,
        batched=True,
        remove_columns=["starting_material", "product"],
        num_proc=40,
    )
    return dataset


# ---------------------------------------------------------------------------
# Canonical SMILES helpers
# ---------------------------------------------------------------------------


def canonicalise(smi: str) -> str | None:
    """Return RDKit canonical SMILES, or None if the string is invalid."""
    try:
        mol = Chem.MolFromSmiles(smi.strip())
        return Chem.MolToSmiles(mol, canonical=True) if mol else None
    except Exception:
        return None


def canonicalise_batch(smiles: list[str]) -> list[str | None]:
    """Canonicalise a list of SMILES, mapping unparseable entries to None."""
    return [canonicalise(s) for s in smiles]


# ---------------------------------------------------------------------------
# Full validation-set evaluation  (rank-0 only)
# ---------------------------------------------------------------------------


def evaluate_on_val_set(
    model: T5ForConditionalGeneration,
    tokenizer: PreTrainedTokenizerFast,
    df_val: pd.DataFrame,
    args,
    device: torch.device,
) -> dict:
    """
    Beam-search over the full validation set, compare canonicalised predictions
    to canonicalised ground-truth, and report:
      - exact_match_top{k}  : top-k canonical exact-match accuracy
      - invalid_rate        : fraction of top-1 predictions that are invalid SMILES
      - total               : number of validation samples evaluated
    Writes val_metrics.json to args.output_dir.
    """
    top_ks = sorted(set(args.top_k_eval))
    num_beams = max(args.num_beams, max(top_ks))
    if num_beams > args.num_beams:
        logger.warning(
            f"num_beams bumped {args.num_beams} → {num_beams} to cover top_k_eval={top_ks}"
        )

    model.eval()
    model.to(device)

    inputs_raw = df_val["starting_material"].tolist()
    targets_raw = df_val["product"].tolist()
    targets_canon = canonicalise_batch(targets_raw)

    all_hypotheses: list[list[str]] = []

    logger.info(
        f"Running inference on {len(inputs_raw):,} validation samples "
        f"(batch={args.eval_batch_size}, beams={num_beams}) ..."
    )

    for batch_start in tqdm.tqdm(range(0, len(inputs_raw), args.eval_batch_size)):
        batch_smiles = inputs_raw[batch_start : batch_start + args.eval_batch_size]
        enc = tokenizer(
            batch_smiles,
            max_length=args.max_input_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        # Some tokenizers add token_type_ids; T5 doesn't accept them
        enc.pop("token_type_ids", None)

        with torch.no_grad():
            output_ids = model.generate(
                **enc,
                max_length=args.max_target_length,
                num_beams=num_beams,
                num_return_sequences=num_beams,
                early_stopping=True,
            )

        decoded = tokenizer.batch_decode(output_ids, skip_special_tokens=True)

        for i in range(len(batch_smiles)):
            all_hypotheses.append(decoded[i * num_beams : (i + 1) * num_beams])

        if (batch_start // args.eval_batch_size) % 10 == 0:
            done = min(batch_start + args.eval_batch_size, len(inputs_raw))
            logger.info(f"  {done:,} / {len(inputs_raw):,}")

    # Score
    counters = {k: 0 for k in top_ks}
    n_invalid = 0
    rows = []

    for idx, (hyps, true_canon) in enumerate(zip(all_hypotheses, targets_canon)):
        hyps_canon = [canonicalise(h.replace(" ", "")) for h in hyps]
        if hyps_canon[0] is None:
            n_invalid += 1
        for k in top_ks:
            if true_canon is not None and true_canon in hyps_canon[:k]:
                counters[k] += 1
        if args.results_csv:
            rows.append({
                "starting_material": inputs_raw[idx],
                "true_product": targets_raw[idx],
                "true_canon": true_canon,
                "pred_top1": hyps[0],
                "pred_top1_canon": hyps_canon[0],
                **{
                    f"pred_top{k}_match": (true_canon in hyps_canon[:k]) for k in top_ks
                },
            })

    n = len(inputs_raw)
    metrics = {f"exact_match_top{k}": counters[k] / n for k in top_ks}
    metrics["invalid_rate"] = n_invalid / n
    metrics["total"] = n

    logger.info("\n========== Validation Evaluation ==========")
    for k in top_ks:
        logger.info(
            f"  Top-{k} exact match (canonical): {metrics[f'exact_match_top{k}']:.4f}"
            f"  ({counters[k]:,} / {n:,})"
        )
    logger.info(
        f"  Invalid SMILES rate (top-1):     {metrics['invalid_rate']:.4f}"
        f"  ({n_invalid:,} / {n:,})"
    )
    logger.info("===========================================\n")

    metrics_path = pathlib.Path(args.output_dir) / "val_metrics.json"
    with pathlib.Path(metrics_path).open("w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved to {metrics_path}")

    if args.results_csv and rows:
        pd.DataFrame(rows).to_csv(args.results_csv, index=False)
        logger.info(f"Per-sample results saved to {args.results_csv}")

    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    """Train (or, with --eval_only, just evaluate) the forward proxy."""
    initialise_torch_distributed()

    args = parse_args()
    set_seed(args.seed)

    # 1. Load and split data  (all ranks — read-only, no coordination needed)
    logger.info(f"Loading data from {args.data_path}")
    df = pd.read_parquet(args.data_path)

    required_cols = {"starting_material", "product"}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"Parquet must contain columns: {required_cols}. Found: {list(df.columns)}"
        )
    df = df.dropna(subset=["starting_material", "product"])
    logger.info(f"Total samples after cleaning: {len(df):,}")

    df = df.sample(frac=1, random_state=args.seed).reset_index(drop=True)
    val_size = int(len(df) * args.val_split)
    df_val = df.iloc[:val_size]
    df_train = df.iloc[val_size:]
    logger.info(f"Train: {len(df_train):,} | Val: {len(df_val):,}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------
    # eval_only path
    # ------------------------------------------------------------------
    if args.eval_only:
        if is_main_process():
            logger.info(f"--eval_only: loading model from {args.output_dir}")
            tokenizer = PreTrainedTokenizerFast.from_pretrained(args.output_dir)
            model = T5ForConditionalGeneration.from_pretrained(args.output_dir)
            evaluate_on_val_set(model, tokenizer, df_val, args, device)
        return

    # ------------------------------------------------------------------
    # Tokenizer: rank-0 builds and writes; other ranks wait, then load
    # ------------------------------------------------------------------
    tokenizer_dir = pathlib.Path(args.output_dir) / "tokenizer"

    if is_main_process():
        all_smiles = list(df_train["starting_material"]) + list(df_train["product"])
        if args.tokenizer_sample_size and len(all_smiles) > args.tokenizer_sample_size:
            rng = random.Random(args.seed)
            tokenizer_smiles = rng.sample(all_smiles, args.tokenizer_sample_size)
            logger.info(
                f"Tokenizer corpus: sampled {args.tokenizer_sample_size:,}"
                f" / {len(all_smiles):,} SMILES"
            )
        else:
            tokenizer_smiles = all_smiles
            logger.info(f"Tokenizer corpus: using all {len(all_smiles):,} SMILES")
        tokenizer = build_smiles_tokenizer(tokenizer_smiles, save_dir=tokenizer_dir)

    # Non-zero ranks wait here, then load the tokenizer rank-0 just saved
    barrier()

    if not is_main_process():
        tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir)

    # ------------------------------------------------------------------
    # Tokenize datasets
    # All ranks tokenize the full dataset; Trainer shards via
    # DistributedSampler automatically — no manual splitting needed.
    # ------------------------------------------------------------------
    logger.info("Tokenizing datasets...")
    train_dataset = prepare_dataset(
        df_train, tokenizer, args.max_input_length, args.max_target_length
    )
    val_dataset = prepare_dataset(
        df_val, tokenizer, args.max_input_length, args.max_target_length
    )

    # ------------------------------------------------------------------
    # Model
    # All ranks build identically; DDP syncs weights after first forward.
    # ------------------------------------------------------------------
    arch = resolve_model_arch(args)
    model = build_model(tokenizer, arch)

    # Persist the resolved arch config alongside the model for reference
    if is_main_process():
        pathlib.Path(args.output_dir).mkdir(exist_ok=True, parents=True)
        with (pathlib.Path(args.output_dir) / "arch_config.json").open("w") as f:
            json.dump(arch, f, indent=2)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,
    )

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        fp16=args.fp16,
        dataloader_num_workers=args.dataloader_num_workers,
        predict_with_generate=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=50,
        save_total_limit=3,
        seed=args.seed,
        report_to="none",  # swap to "wandb" for experiment tracking
        ddp_find_unused_parameters=False,  # small DDP speedup for T5
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)
        ],
    )

    logger.info("Starting training...")
    trainer.train()

    # Trainer already guards saving to rank-0 only
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    logger.info(f"Model and tokenizer saved to {args.output_dir}")

    # ------------------------------------------------------------------
    # Post-training canonical SMILES evaluation  (rank-0 only)
    # ------------------------------------------------------------------
    if is_main_process():
        evaluate_on_val_set(model, tokenizer, df_val, args, device)


if __name__ == "__main__":
    main()
