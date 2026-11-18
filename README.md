[![CI](https://github.com/ai4sd/llm-chem-bench/actions/workflows/ci.yaml/badge.svg)](https://github.com/ai4sd/llm-chem-bench/actions/workflows/ci.yaml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Open in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/jannisborn/GraniteChem)

# GraniteChem

This repo contains the code to reproduce the results of the paper:

> [**A General-Purpose Model for the Chemistry Discovery Cycle**](https://arxiv.org/abs/2612.15588)

GraniteChem is a chemistry language model covering a wide task range across the chemistry discovery cycle (Design–Make–Test–Analyse), including general chemistry reasoning, molecular design, forward reaction prediction, retrosynthesis and spectroscopic structure elucidation.
Built on
[`ibm-granite/granite-3.3-8b-base`](https://huggingface.co/ibm-granite/granite-3.3-8b-base), GraniteChem is trained on over 85B tokens via SFT, followed by GRPO with shaped chemistry rewards.
It matches and often outperforms specialist models on their own tasks, while sustaining strong performance across all domains.

Experimental **wet-lab validation** was carried out on two structurally novel RIPK3 inhibitor candidates, designed and synthesis-planned by GraniteChem and then synthesised and assayed in-house. (See paper for more details.)

![GraniteChem across the chemistry discovery cycle, and the four-stage training pipeline](docs/figure1.png)



## What is in here

While the released model is at
[huggingface.co/ibm-research/granite-chem](https://huggingface.co/ibm-research/granite-chem), and
can be tried in the browser in [this Space](https://huggingface.co/spaces/jannisborn/GraniteChem),
here you can find the code for:

- **Dataset preparation** — Every dataset can be rebuilt from public sources by the scripts in
  [`data/`](data/). One script per dataset, named after the dataset it produces, plus the prompt templates. Sources, record formats and everything needed can be found in [`data/README.md`](data/README.md).
- **Supervised and post-training** — [`scripts/train_sft.py`](scripts/train_sft.py) and
  [`scripts/train_grpo.py`](scripts/train_grpo.py), driven by the four stage
  configs in [`configs/`](configs/) and built on
  [TRL](https://github.com/huggingface/trl). The supervised stages add a Number
  Token Loss ([`ntloss`](https://pypi.org/project/ntloss/); Zausinger et al.,
  ICML 2025). The GRPO step used the specifically designed rewards in [`src/lcb/modelling/`](src/lcb/modelling/):
  `reward_*` modules for molecular design, retrosynthesis round-trip and route
  diversity, NMR spectra and multiple-choice answers, with the `oracle_*`
  wrappers that call the frozen models they depend on.
- **Evaluation harness** — [`src/lcb/evaluation/`](src/lcb/evaluation/), with
  the CLI at [`scripts/eval.py`](scripts/eval.py) (installed as
  `granitechem-eval`): inference, per-task evaluators, pass@*k* scoring,
  benchmark routing and the retro consensus. Specialist baselines in
  [`scripts/baselines/`](scripts/baselines/).
- **Auxiliary models** — training code for the models the rewards and scorers
  depend on: the BiMCA affinity oracle, the two forward-reaction proxies and the
  HOSE-code ¹³C shift database. See
  [Additional models](#additional-models) for what each is used for and where
  the third-party ones come from.

#### Repository layout:

| Path | Contents |
|---|---|
| `src/lcb/evaluation/` | Evaluation harness: inference, per-task evaluators, scorers, CLI |
| `src/lcb/modelling/` | Trainers, Number Token Loss, `reward_*` functions and `oracle_*` wrappers |
| `src/lcb/predictors/` | Auxiliary models: HOSE ¹³C shift predictor, Boltz-2 co-folding |
| `configs/` | The four stage configs, oracle architectures, DeepSpeed and chat templates |
| `data/` | Dataset preparation — see [data/README.md](data/README.md) |
| `scripts/` | Training entry points, evaluation CLI, specialist baselines |
| `clusters/cscs/` | Container image, environment descriptor and Slurm launchers |
| `demo/` | A small CPU demo of the data, evaluation and reward code — see [Demo](#demo) |

#### System requirements

| | |
|---|---|
| Operating system | Linux (x86-64 or aarch64) or macOS. No Windows support is claimed. |
| Python | 3.11 — pinned, `requires-python = ">=3.11,<3.12"` |
| Package manager | [uv](https://docs.astral.sh/uv/) |
| Dependencies | every package is pinned exactly in `uv.lock`; `uv sync --locked` reproduces the environment rather than re-resolving it |
| GPU | needed only for training and vLLM generation (CUDA). Scoring, dataset preparation, the test suite and the demo below run on CPU. |

Tested on:

- **Ubuntu 24.04, Python 3.11** — lint and the test suite, on every push (see
  [`.github/workflows/ci.yaml`](.github/workflows/ci.yaml)).
- **macOS 15.7, arm64, Python 3.11** — the test suite and the demo below.
- **CSCS Alps GH200 nodes (aarch64, CUDA 12)** — every training and generation run
  reported in the paper, inside the container built from
  [`clusters/cscs/container/Dockerfile`](clusters/cscs/container/Dockerfile)
  (base image `vllm/vllm-openai:v0.10.2`).

#### Install

```bash
git clone https://github.com/ai4sd/llm-chem-bench.git
cd llm-chem-bench

uv sync                    # base install (CPU: scoring, analysis)
uv sync --extra gpu        # vLLM, DeepSpeed, Liger kernels for training and generation
uv sync --extra eval       # ChemBench, for the text benchmarks
uv sync --extra data       # what data/ needs to rebuild the datasets
uv sync --extra analysis   # DRFP, for the route-diversity reward ablation only
```

**Typical install time.** The base install downloads about 1.1 GB of wheels and took
78 s on a laptop with a fast connection (macOS 15.7, arm64); a later `uv sync` with a
warm cache takes seconds. It is download-bound, so expect several minutes more on a
slow link, and more again for the `gpu` extra, whose CUDA builds of PyTorch, vLLM and
DeepSpeed are considerably larger.

GPU work (training and vLLM generation) needs the `gpu` extra and CUDA. On CSCS
Alps use the container image instead, see
[clusters/cscs/README.md](clusters/cscs/README.md).

## Demo

**Try the model in the browser.**
[🧪 GraniteChem on Hugging Face Spaces](https://huggingface.co/spaces/jannisborn/GraniteChem) runs
the released weights on a GPU and renders the molecules it proposes, so you can put a prompt to the
model without installing anything; it needs a Hugging Face account, since the Space runs on ZeroGPU
and the quota is per user.

Additionally, a small demo on simulated data, which needs no model weights, no GPU and no network:

```bash
uv run python demo/run_demo.py
```

It writes a six-record benchmark using the same helpers every script in `data/` uses,
shows how the harness routes those files to benchmarks, scores a set of stand-in
answers — deliberately a mix of correct, wrong and malformed — with the real
`scripts/eval.py evaluate` command, and applies the stage-3 GRPO reward to the same
answers. The metrics it prints are the ones the paper's tables are made of.

Expected output:

```
[1] wrote 3 reaction and 3 question records
    one record looks like: {"messages": [{"content": "Predict the product of this reaction: CC(=O)O.CCO", "eval_func": "smi...
[2] mmlu_chem_demo.parquet -> benchmark 'mmlu_chem'
[2] rxn_fwd_demo.parquet -> benchmark 'rxn_fwd'
[3] wrote 3 stand-in answers -> inference_rxn_fwd.jsonl
[3] wrote 3 stand-in answers -> inference_mmlu_chem.jsonl
[3] running: scripts/eval.py evaluate --model demo-no-model --output-dir <repo>/demo/out --no-text --only rxn_fwd,mmlu_chem --pass-at-ks 1
[3] rxn_fwd    : pass@1 0.67  validity 1.00  n=3
[3] mmlu_chem  : accuracy 0.67  no-answer rate 0.33  n=3
[3]              (the third answer names no A-J letter, so it counts as
[3]               an abstention rather than a wrong answer)
[4] reward 1.000  (exact)  predicted CCOC(C)=O
[4] reward 1.000  (exact)  predicted OCc1ccccc1
[4] reward 0.100  (partial credit)  predicted CC(=O)OC

[ok] every expected value matched. Outputs are in <repo>/demo/out
```

Every one of those numbers is asserted, so the demo is also a smoke test: it exits
non-zero if any of them changes. Outputs are left in `demo/out/` for inspection —
`results.json`, the per-row scoring in `eval_*.jsonl`, and the simulated benchmark in
`data/`.

**Expected run time: about 6 s** on a 2023 laptop (arm64, CPU only), almost all of it
importing RDKit and the harness. On macOS the *first* run after a fresh install can
take a couple of minutes, because the operating system verifies each newly downloaded
binary library the first time it is loaded; subsequent runs are at the 6 s figure.

The demo stops short of generation, which needs the 8B checkpoint and a GPU — see
[Evaluation](#evaluation) for that path. As a second check that needs nothing either,
the test suite runs on CPU with no weights, no data files and no network:

```bash
uv run pytest -m "not needs_ckpt and not slow"      # 286 tests, about 15 s
```



## Data

Every dataset in the paper is rebuilt by one script in [data/](data/), named
after the dataset it produces, so the mixture tables map one-to-one onto files.
All sources are public; Pistachio is commercial, and the reaction scripts read
public USPTO data just as well.

| Stage | Datasets |
|---|---|
| 1 — SFT | reactions (forward, retrosynthesis, reagents), protein-conditioned design, simulated ¹³C and ¹H+¹³C NMR, synthesis procedures, ChemRxiv Q&A, Nemotron STEM and math, Tulu 3 |
| 2 — NMR | NMRGym experimental spectra |
| 3 — GRPO | design prompts, retrosynthesis and NMR, the latter two difficulty-filtered |
| 4 — Text | chemistry multiple-choice, decontaminated against the Q&A benchmarks |
| Evaluation | the ten benchmarks of Table 1 |

The prompts are the substance of these scripts: four to six hand-written
paraphrases per task, reproduced verbatim in [data/templates.py](data/templates.py)
and [data/templates_design.py](data/templates_design.py).
[data/README.md](data/README.md) has the per-dataset sources, the record format, and
the ways a rebuild differs from the published files.

## Additional models

The reward functions and the scorers load several frozen models. Four were
trained for this work and are reproduced by the scripts below; three are
third-party downloads.

| Model | Used for | Where to get it | Passed as |
|---|---|---|---|
| GraniteChem checkpoints | the model itself | [huggingface.co/ibm-research/granite-chem](https://huggingface.co/ibm-research/granite-chem) | `--model` |
| BiMCA affinity oracle | design reward and design scoring | trained here: `scripts/train_bimca_oracle.py`, architecture `configs/oracles/bimca_20M.json`, launcher `clusters/cscs/slurm/submit_bimca.sh`. Architecture from [paccmann_predictor](https://github.com/PaccMann/paccmann_predictor) (Born et al., *J. Chem. Inf. Model.* 2022) | `protein_binding_model`, `--bimca-model-path` |
| Forward-reaction proxy, 15M | retrosynthesis reward during training | trained here from scratch: `scripts/train_forward_proxy.py --model_config configs/oracles/forward_proxy_15M.json` | `forward_proxy_model_path` |
| Forward-reaction proxy, 60M | retro round-trip scoring at evaluation | trained here from scratch: `scripts/train_forward_proxy.py --model_config configs/oracles/forward_proxy_60M.json` | `--forward-model-path`, `--t5-model-path` |
| HOSE ¹³C shift database | NMR reward | built here: `scripts/train_hose_predictor.py`, from [NMRGym](https://huggingface.co/datasets/meaw0415/NMRGym) | `nmr_hose_db_path` |
| DFRscore | synthesizability gate | third party: [github.com/Hwoo-Kim/DFRscore](https://github.com/Hwoo-Kim/DFRscore) (Kim et al., *J. Chem. Inf. Model.* 2023) | `synthesizability_model`, `--dfr-model-path` |
| Molecular Transformer | optional second opinion for the retro consensus | third party: [github.com/pschwllr/MolecularTransformer](https://github.com/pschwllr/MolecularTransformer) (Schwaller et al., *ACS Cent. Sci.* 2019, [doi:10.1021/acscentsci.9b00576](https://doi.org/10.1021/acscentsci.9b00576)); run through [OpenNMT-py](https://github.com/OpenNMT/OpenNMT-py) 2.3.0 | `--mt-model-path` |
| RXNMapper | atom mapping for the route-diversity reward | third party, installed as a dependency: [github.com/rxn4chemistry/rxnmapper](https://github.com/rxn4chemistry/rxnmapper) (Schwaller et al., *Sci. Adv.* 2021) | — |

### The two forward-reaction proxies

Both are **T5-architecture encoder–decoders trained from scratch** on
reactants-to-product pairs, with the repository's own SMILES tokenizer — not
fine-tuned from any released T5 or chemistry-T5 checkpoint. The architecture is
T5 ([Raffel et al., *JMLR* 2020](https://jmlr.org/papers/v21/20-074.html)); the
sizes are set by `configs/oracles/forward_proxy_{15M,60M}.json`.

Both run on 4 GPUs (DDP) with per-device batch 256, 32 warmup steps then linear
decay, weight decay 0.01, fp16, and up to 50 epochs with early-stopping
patience 20. Only the peak learning rate differs — `1e-3` for the 15M (which
ran the full 50 epochs) and `2.5e-4` for the 60M (early-stopped at 42). Use the
15M for the training-time reward and the 60M at evaluation; swapping them
changes the reported round-trip numbers.

```bash
torchrun --nproc_per_node=4 scripts/train_forward_proxy.py \
    --data_path    <path-to-reactions.parquet> \
    --output_dir   <path-to-forward-proxy-15M> \
    --model_config configs/oracles/forward_proxy_15M.json \
    --batch_size 256 --learning_rate 1e-3 --warmup_steps 32 \
    --weight_decay 0.01 --epochs 50 --early_stopping_patience 20 --fp16
```

## Training

Each stage is one config plus one launcher. Edit the `/path/to/...` placeholders
in the config first — data, output and oracle paths.

| Stage | Config | What it does |
|---|---|---|
| 1 | `configs/stage1_sft.yaml` | SFT on the chemistry mixture with the Number Token Loss |
| 2 | `configs/stage2_nmr_sft.yaml` | NMR specialisation, replaying 10% of the stage-1 mixture |
| 3 | `configs/stage3_grpo_chem.yaml` | GRPO (DAPO) against the design, retrosynthesis and NMR rewards |
| 4 | `configs/stage4_grpo_text.yaml` | Text re-adaptation with long completions and thinking enabled |

Locally, with `torchrun`:

```bash
torchrun --nproc-per-node=4 scripts/train_sft.py  configs/stage1_sft.yaml
torchrun --nproc-per-node=4 scripts/train_grpo.py configs/stage3_grpo_chem.yaml
```

On Slurm, see [clusters/cscs/README.md](clusters/cscs/README.md). Both the SFT
and GRPO launchers requeue on timeout and resume from the last checkpoint.

> **Reproducing the released weights.** The stage configs carry the
> hyper-parameters the released checkpoints were trained with, including the
> stage-1 and stage-2 `max_length` of 16384 at per-device batch 1. One known
> discrepancy remains: the released stage-3 checkpoint's trainer state ramps to
> a peak learning rate of 5e-7 over its first 403 of 7,359 steps (~5.5% warmup),
> whereas the config and the paper both specify a constant 2e-7 after warmup.
> The config keeps the published value; see the note at the top of
> `configs/stage3_grpo_chem.yaml`.

## Evaluation

```bash
python scripts/eval.py run \
    --model            <path-to-checkpoint> \
    --data-dir         <path-to-test-parquets> \
    --output-dir       results/ \
    --forward-model-path <path-to-forward-proxy-60M> \
    --bimca-model-path   <path-to-bimca-20M> \
    --dfr-model-path     <path-to-dfr-score.pt>
```

`run` does inference then scoring; `infer` and `evaluate` split the two, which
is what you want when generating on GPU and scoring elsewhere.
`list-benchmarks` shows which parquet files route to which benchmark. The same
CLI is installed as `granitechem-eval`.

Notes:

- Retrosynthesis is scored by round-tripping predictions through a forward
  model. `--forward-model-type t5` uses the proxy shipped with the paper, `mt`
  uses the Molecular Transformer, and `combine-retro` merges the two into the
  consensus reported in the paper.
- Molecular design needs both the BiMCA and DFRscore checkpoints; without them
  that task is skipped and the rest still runs.
- The text benchmarks need the `eval` extra.

### Baselines

`scripts/baselines/run_specialist_baselines.py` produces predictions for the
nach0 and LlaSMol specialist baselines in the harness's format, so they can be
scored with the same `evaluate` step.


## License

MIT — see [LICENSE](LICENSE).

## Citation

If you use this code, the released weights or the datasets it rebuilds, please cite
the paper. [`CITATION.cff`](CITATION.cff) carries the same reference in machine-readable
form, which is what GitHub's "Cite this repository" box reads.

```bibtex
@misc{mismetti2026general,
  title         = {A General-Purpose Model for the Chemistry Discovery Cycle},
  author        = {Laura Mismetti and Mariana Alves and Carlo Baldassari and
                   Rhyan Barrett and Sarah de Ruiter and Serafina Di Gioia and
                   Mara Graziani and Flavia Iovane and Anna Kelmanson and
                   R{\'e}mi Schlama and Federico Zipoli and Uros Zivanovic and
                   Joana D. Amaral and Marta B. Afonso and Andreas Krause and
                   Rui Moreira and Cec{\'i}lia M. P. Rodrigues and
                   Philippe Schwaller and Tiago Rodrigues and Teodoro Laino and
                   Jannis Born and Marvin Alberts},
  year          = {2026},
  eprint        = {2612.15588},
  archivePrefix = {arXiv},
  primaryClass  = {physics.chem-ph},
  doi           = {10.48550/arXiv.2612.15588},
  url           = {https://arxiv.org/abs/2612.15588}
}
```
