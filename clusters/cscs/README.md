# Running GraniteChem on CSCS Alps

The launchers in `slurm/` were written for the CSCS Alps machine (`clariden`,
4×GH200 per node) and are what produced the released checkpoints. They should
port to any Slurm cluster with the container engine, but the paths, account and
partitions below are Alps-specific. General CSCS documentation lives at
<https://docs.cscs.ch/>.

Everything here assumes you submit **from the repository root**, so that
`$SLURM_SUBMIT_DIR` is the checkout the workers run from. Set `REPO_DIR` to
override.

## Layout

| Path | What it is |
|---|---|
| `container/Dockerfile` | Image definition: vLLM plus this package and its `gpu`/`eval` extras |
| `edf/granitechem.toml` | Container Engine descriptor template; copy to `$HOME/.edf/` |
| `slurm/common.sh` | Shared worker setup (caches, NCCL/Slingshot tuning, rendezvous) |
| `slurm/submit_*.sh` | Batch scripts you `sbatch` |
| `slurm/worker_*.sh` | Per-node bodies, started by `srun` from the submit script |

## One-time setup

1. **Storage.** Keep code and checkpoints on project or scratch storage, not in
   `$HOME` (which is quota-limited). Scratch is purged after 30 days without
   access.

2. **Podman.** Create `$HOME/.config/containers/storage.conf`:

   ```toml
   [storage]
   driver = "overlay"
   runroot = "/dev/shm/$USER/runroot"
   graphroot = "/dev/shm/$USER/root"
   ```

3. **Build the image** and squash it for the cluster's container engine:

   ```bash
   podman build -t granitechem:latest -f clusters/cscs/container/Dockerfile .
   enroot import -x mount -o /path/to/containers/granitechem.sqsh \
       podman://granitechem:latest
   ```

4. **Install the environment descriptor.** Copy `edf/granitechem.toml` to
   `$HOME/.edf/granitechem.toml` and set `image` to the `.sqsh` you just built,
   adjusting the mounts to your project and scratch paths. The launchers use
   `--environment=granitechem`; override with `CONTAINER_ENV=<edf name>`.

   Check it interactively:

   ```bash
   srun -A <account> --nodes=1 --gpus-per-node=4 --partition=debug \
       --time=1:00:00 --environment=granitechem --container-workdir=$PWD --pty bash
   ```

## Submitting the training stages

Pass your account with `-A`; the scripts do not hard-code one. Logs go to
`logs/` relative to the submission directory, plus a copy in the run's
`output_dir`.

```bash
mkdir -p logs

# Stage 1 - SFT with Number Token Loss
sbatch -A <account> --nodes=4 --partition=normal --job-name=stage1 \
    clusters/cscs/slurm/submit_sft.sh -c configs/stage1_sft.yaml

# Stage 2 - NMR specialisation (same launcher, different config)
sbatch -A <account> --nodes=4 --partition=normal --job-name=stage2 \
    clusters/cscs/slurm/submit_sft.sh -c configs/stage2_nmr_sft.yaml

# Stage 3 - GRPO on the chemistry tasks
sbatch -A <account> --nodes=4 --partition=normal --job-name=stage3 \
    clusters/cscs/slurm/submit_grpo.sh -c configs/stage3_grpo_chem.yaml

# Stage 4 - text adaptation
sbatch -A <account> --nodes=4 --partition=normal --job-name=stage4 \
    clusters/cscs/slurm/submit_grpo.sh -c configs/stage4_grpo_text.yaml
```

Edit the `/path/to/...` placeholders in the config first (data, output and
oracle paths). Both launchers requeue themselves on timeout or failure, up to
`MAX_RESTARTS` (default 5), and the trainer resumes from the last checkpoint in
`output_dir`.

## Evaluating a checkpoint

```bash
sbatch -A <account> --nodes=1 --partition=normal --job-name=eval \
    clusters/cscs/slurm/submit_eval.sh \
        -m /path/to/checkpoint \
        -d /path/to/data/test \
        -s /path/to/results \
        -f $ARTIFACTS/forward_proxy_60M \
        -b $ARTIFACTS/bimca_20M_long \
        -x $ARTIFACTS/dfr_score.pt
```

For gated HuggingFace models, `export HF_TOKEN=...` before submitting; it is
inherited through the environment and never passed on the command line. Run
`clusters/cscs/slurm/submit_eval.sh -h` for the remaining options (sampling,
thinking delimiter, chat template, RoPE scaling).

## Training the oracles

```bash
# BiMCA affinity oracle (molecular-design reward)
sbatch -A <account> --nodes=1 --partition=normal --job-name=bimca \
    clusters/cscs/slurm/submit_bimca.sh -n bimca_20M_long \
        -o /path/to/output -d /path/to/bimca_reward_model \
        -a configs/oracles/bimca_20M.json

# T5 forward-reaction proxy (retrosynthesis reward and retro scoring)
sbatch -A <account> --nodes=1 --partition=normal --job-name=fwd-proxy \
    clusters/cscs/slurm/submit_fwd_proxy.sh \
        -a configs/oracles/forward_proxy_60M.json \
        -d /path/to/forward_train.parquet -o /path/to/output
```

Expected input layouts are documented in [data/README.md](../../data/README.md).

## Useful commands

| Command | What it does |
|---|---|
| `sinfo` | Partitions and how busy they are |
| `squeue -u $USER` | Your queued and running jobs |
| `scancel <job id>` | Cancel a job |
| `scontrol show job <job id>` | Full job detail, including the requeue count |
