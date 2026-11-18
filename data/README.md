# Datasets

This folder holds the dataset-preparation code. Run each script as a module from
the repository root:

```bash
python -m data.prep_rxn_train --help
```

Install the preparation dependencies with `uv sync --extra data`. The two
scripts that call a language model (`prep_nemotron.py` and `chemrxiv_qa/`) also
need vLLM from the `gpu` extra, or an OpenAI-compatible endpoint via
`--base-url`.

Each script writes every split it has data for, so one invocation produces the
training set and the matching benchmark.

## Record format

Every file is a parquet of chat records:

| Column | Contents |
|---|---|
| `messages` | `[{content, role, eval_func}]` - a user turn, plus an assistant turn for training splits |
| `target` | The reference answer the reward or the scorer compares against |
| `answer` | The full templated assistant reply (NMR sets) |
| `protein`, `desired_properties` | Target sequence and the requested constraints (design sets) |

`eval_func` on the user turn is what the evaluation harness routes on:
`smiles_eval`, `retro`, `nmr_eval`, `mol_gen_affinity`, `mqc`, or absent. The
**file stem is the dataset name** the training configs refer to: `dataset_weights`
keys in the GRPO configs and `specialised_datasets` in the stage-2 config are
matched against these stems, so renaming an output file changes which data a run
picks up.

Test splits carry the prompt only; train and eval splits also carry the
reference answer as an assistant turn. The exception is molecular design, which
has no single right answer: there the assistant turn holds the answer
*template*, with a literal `{smiles}` for the scorer to fill.

## Prompts

Each task has four to six paraphrased prompts, each paired with a matching
answer phrasing. They are collected in [templates.py](templates.py) and
[templates_design.py](templates_design.py), and the prep scripts pick one per
record.

## Datasets

### Stage 1 - supervised fine-tuning (paper Table 2)

Every row of Table 2, in the paper's order. The dataset name is the output file
stem; a script that builds several of them takes a flag to pick one.

| Dataset | Task | Source | Script |
|---|---|---|---|
| `rxn_fwd_train` | Forward reaction | [Pistachio](https://www.nextmovesoftware.com/pistachio.html) (commercial), or public USPTO / [ORDerly](https://github.com/sustainable-processes/ORDerly) via `--source uspto` | [prep_rxn_train.py](prep_rxn_train.py) `--task forward` |
| `rxn_retro_train` | Retrosynthesis | as above | [prep_rxn_train.py](prep_rxn_train.py) `--task retro` |
| `rxn_rsc_train` | Reagent prediction | as above | [prep_rxn_train.py](prep_rxn_train.py) `--task reagents` |
| `mol_generation_train` | Protein-conditioned design | [BindingDB](https://www.bindingdb.org/) | [prep_mol_generation_train.py](prep_mol_generation_train.py) |
| `nmr_13C_sim` | 13C elucidation (simulated) | [Multimodal Spectroscopic Dataset](https://doi.org/10.5281/zenodo.11611177) (Alberts et al. 2024), NMR columns only | [prep_nmr_sim.py](prep_nmr_sim.py) `--task 13C` |
| `nmr_1H_13C_sim` | 1H+13C elucidation (simulated) | as above | [prep_nmr_sim.py](prep_nmr_sim.py) `--task 1H_13C` |
| `procedure_train` | Synthesis procedure generation | Pistachio patent paragraphs, normalised to `Step N:` instructions with standardised quantities | [prep_procedure_train.py](prep_procedure_train.py) |
| `chemrxiv_qa` | Chemistry QA | ChemRxiv preprints, questions generated from them | [chemrxiv_qa/](chemrxiv_qa/) |
| `nemotron_stem` | STEM reasoning CoT | [Nemotron post-training data](https://huggingface.co/datasets/nvidia/Llama-Nemotron-Post-Training-Dataset) | [prep_nemotron.py](prep_nemotron.py) `--subset stem` |
| `nemotron_math` | Math reasoning CoT | as above | [prep_nemotron.py](prep_nemotron.py) `--subset math` |
| `tulu` | General instruction following | [Tulu 3 SFT mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) | [prep_tulu.py](prep_tulu.py) |

### Stage 2 - NMR specialisation

| Dataset | Source | Script |
|---|---|---|
| `{13C,1H_13C}_train_nmr_gym_de_novo` | [NMRGym](https://huggingface.co/datasets/meaw0415/NMRGym) (access granted by the authors) | [prep_nmr_gym.py](prep_nmr_gym.py) |

### Stage 3 - chemistry GRPO (paper Table 3)

| Dataset | Source | Script |
|---|---|---|
| `mol_affinity_grpo_train_v2` | BindingDB design prompts | [prep_mol_generation_train.py](prep_mol_generation_train.py) `--grpo` |
| `rxn_retro_train` | Reaction set, difficulty-filtered | [prep_rxn_train.py](prep_rxn_train.py) then [prep_grpo_chem.py](prep_grpo_chem.py) `--task retro` |
| `13C_train_grpo`, `1H_13C_train_grpo` | NMRGym, difficulty-filtered | [prep_nmr_gym.py](prep_nmr_gym.py) then [prep_grpo_chem.py](prep_grpo_chem.py) `--task nmr` |

The difficulty filter needs each prompt annotated with how many of eight sampled
completions recover the reference (`target_occurence`). Produce that with
`scripts/eval.py infer --num-samples 8` and, for retrosynthesis, the forward
proxy for the round trip.

The design pool takes no difficulty filter: the score counts how many sampled
completions recover a reference answer, and design has none, since the BiMCA
oracle scores whatever is generated. Each BindingDB pair contributes several
prompts with different constraint sets, so `--grpo-rows` sets the pool size.

### Stage 4 - text adaptation

| Dataset | Source | Script |
|---|---|---|
| `chem_mqc` | A chemistry multiple-choice pool, decontaminated against the three Q&A benchmarks | [prep_chem_mqc.py](prep_chem_mqc.py) |

### Evaluation benchmarks

| Dataset | Source | Script |
|---|---|---|
| Molecular design (`binding_test`) | BindingDB | [prep_mol_generation_train.py](prep_mol_generation_train.py) |
| Forward reaction, retrosynthesis | Pistachio or USPTO | [prep_rxn_train.py](prep_rxn_train.py) |
| NMRGym 13C, 1H+13C | [NMRGym](https://huggingface.co/datasets/meaw0415/NMRGym) | [prep_nmr_gym.py](prep_nmr_gym.py) |
| NMR-Alberts | [zenodo.org/records/15496312](https://zenodo.org/records/15496312) | [prep_nmr_experimental.py](prep_nmr_experimental.py) |
| NMR-AstraZeneca | [zenodo.org/records/16076914](https://zenodo.org/records/16076914), in `past_experiments.tar.xz.part*` at `past_experiments/ChemXriv/8.0_Experimenta_Data/` | [prep_nmr_experimental.py](prep_nmr_experimental.py) |
| MMLU-chem, MMLU-Pro-chem | [cais/mmlu](https://huggingface.co/datasets/cais/mmlu), [TIGER-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | [prep_mmlu_chem.py](prep_mmlu_chem.py) |
| ChemBench | [lamalab-org/chembench](https://github.com/lamalab-org/chembench) | none needed; run through the `eval` extra |

## Oracle training data

`scripts/train_bimca_oracle.py` (and `clusters/cscs/slurm/submit_bimca.sh`)
expect a folder containing:

| File | Contents |
|---|---|
| `train_with_negative.csv` | Training pairs, including sampled negatives |
| `dev.csv` | Validation pairs. The worker warns and falls back to `test.csv` when absent |
| `test.csv` | Held-out pairs |
| `targets.smi`, `ligands.smi` | Protein and ligand pools referenced by the CSV columns |
| `tokenizer/` | SMILES tokenizer directory (pytoda `SMILESTokenizer`) |

`scripts/train_hose_predictor.py` expects a pickle of records carrying SMILES
and 13C shift lists (NMRGym format) and writes `hose_code_db.pkl`, which is what
`nmr_hose_db_path` points at.

`scripts/train_forward_proxy.py` expects a reactants-to-product table; the
hyper-parameters for both released proxies are in the top-level
[README](../README.md).
