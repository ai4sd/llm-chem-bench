"""Forward reaction-prediction models used for retrosynthesis round-trip eval.

The default is the **Molecular Transformer** (Schwaller et al., 2019), which is
the standard forward model used for round-trip retro accuracy in the literature,
so results are comparable to prior work. A T5 forward model (as in the reference
harness) is also provided as an alternative backend.

Every backend implements :meth:`ForwardModel.predict`, mapping a batch of
precursor SMILES to a ranked list of candidate product SMILES (canonicalized).
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional

import tqdm
from loguru import logger

from .smiles import canonicalize_many, smi_detokenize, smi_tokenize


class ForwardModel(ABC):
    """A forward reaction predictor: precursors -> ranked candidate products."""

    @abstractmethod
    def predict(self, precursors: List[str]) -> List[List[str]]:
        """Return, per input, a ranked list of canonical product SMILES."""


def _tail(path: Path, n_lines: int = 40) -> str:
    """Last ``n_lines`` of a log file (best-effort), for error messages."""
    try:
        return "\n".join(Path(path).read_text().splitlines()[-n_lines:])
    except Exception as exc:
        return f"(could not read {path}: {exc})"


def _contiguous_split(items: List, n: int) -> List[List]:
    """Split ``items`` into ``n`` contiguous chunks (sizes differ by <=1).

    Contiguous so concatenating per-chunk results back in chunk order
    reconstructs the original row order.
    """
    n = max(1, n)
    k, r = divmod(len(items), n)
    out, start = [], 0
    for i in range(n):
        size = k + (1 if i < r else 0)
        out.append(items[start : start + size])
        start += size
    return out


class MolecularTransformerForwardModel(ForwardModel):
    """Molecular Transformer via upstream OpenNMT-py 2.3.0's ``onmt_translate``.

    2.3.0 is the last upstream release that still exposes the API the MT
    checkpoints were trained against (``onmt.utils.misc.split_corpus``) while
    supporting modern torch/CUDA -- so it loads a 1.1.x-fork-trained forward
    checkpoint AND runs on current datacenter GPUs (verified ~0.68 Top-1). It
    can't share this harness env (its own torch/torchtext), so translation runs
    as a subprocess under ``mt_python`` (``mt_python -m onmt.bin.translate``).

    ``onmt_translate`` addresses a single GPU (``-gpu 0``), so multi-GPU is N
    subprocesses -- one per device, pinned via ``CUDA_VISIBLE_DEVICES`` (each
    then sees its GPU as device 0) -- over a contiguous split of the precursors
    (order-preserving). Input is atom-level tokenized SMILES (standard MT
    training format); output is detokenized and canonicalized. The checkpoint is
    a forward model trained on USPTO (e.g. ``MIT_mixed_augm`` / ``STEREO_mixed_augm``).
    """

    def __init__(  # noqa: D107 - arguments documented in the class docstring
        self,
        model_path: str,
        beam_size: int = 5,
        n_best: Optional[int] = None,
        batch_size: int = 1024,
        max_length: int = 300,
        mt_python: str = "python",
        gpus: Optional[List[str]] = None,
        poll_interval: float = 2.0,
        log_dir: Optional[str] = None,
    ):
        self.model_path = model_path
        self.beam_size = beam_size
        self.n_best = n_best if n_best is not None else beam_size
        self.batch_size = batch_size
        self.max_length = max_length
        self.mt_python = mt_python
        # None -> auto-detect at predict time; [] -> CPU; ["0","1"] -> those GPUs.
        self.gpus = gpus
        self.poll_interval = poll_interval
        # Where per-shard worker stdout+stderr logs go (persists past the temp
        # dir so a crash/hang is inspectable). None -> alongside the temp files.
        self.log_dir = log_dir

    def _devices(self) -> List[str]:
        """Resolve the device list: explicit if given, else all visible CUDA GPUs
        (detected with this env's torch), else ``[]`` for CPU."""
        if self.gpus is not None:
            return self.gpus
        try:
            import torch

            n = torch.cuda.device_count()
        except Exception:
            n = 0
        return [str(i) for i in range(n)]

    def _translate_cmd(self, model: str, src: Path, out: Path, gpu: bool) -> List[str]:
        """The ``onmt_translate`` argv (OpenNMT-py 2.3.0) for one shard, run as
        ``mt_python -m onmt.bin.translate``. GPU shards pass ``-gpu 0`` and rely on
        CUDA_VISIBLE_DEVICES to select the physical device."""
        cmd = [
            self.mt_python,
            "-m",
            "onmt.bin.translate",
            "-model",
            model,
            "-src",
            str(src),
            "-output",
            str(out),
            "-beam_size",
            str(self.beam_size),
            "-n_best",
            str(self.n_best),
            "-max_length",
            str(self.max_length),
            "-batch_size",
            str(self.batch_size),
        ]
        if gpu:
            cmd += ["-gpu", "0"]
        return cmd

    def _await_with_progress(self, procs, outs, logs, total: int) -> None:
        """Block until every subprocess exits, driving one tqdm bar off the
        output files' line counts (rxn translate writes n_best lines per input
        as it goes). Raises if any shard exits non-zero, quoting its log tail."""
        with tqdm.tqdm(total=total, desc="forward[MT]", unit="rxn") as bar:
            while any(p.poll() is None for p in procs):
                done = (
                    sum(len(o.read_text().splitlines()) for o in outs if o.exists())
                    // self.n_best
                )
                bar.update(min(done, total) - bar.n)
                time.sleep(self.poll_interval)
            bar.update(total - bar.n)
        for i, p in enumerate(procs):
            if p.returncode != 0:
                raise RuntimeError(
                    f"Molecular Transformer shard {i} failed (exit {p.returncode}). "
                    f"Worker log {logs[i]}:\n{_tail(logs[i])}"
                )

    def predict(self, precursors: List[str]) -> List[List[str]]:
        """Predict ranked products for each precursor set, order preserved."""
        if not precursors:
            return []
        devices = self._devices()
        gpu = bool(devices)
        chunks = _contiguous_split(precursors, max(1, len(devices)))

        # Worker logs go to node-local disk (NOT the PVC/--output-dir): a worker
        # must not hold an open write handle on a network mount -- if that mount
        # drops mid-run, the write blocks in uninterruptible I/O and the worker
        # wedges idle on the GPU. Local logs also survive a mount outage so the
        # failure is inspectable. Honors TMPDIR (point it at node-local disk).
        log_root = (
            Path(self.log_dir)
            if self.log_dir
            else Path(tempfile.gettempdir()) / "mt_logs"
        )
        log_root.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory() as tmp:
            # Stage the checkpoint to node-local disk ONCE. Otherwise all N workers
            # read the same file off the (network-mounted) PVC simultaneously at
            # launch, which can overwhelm the mount daemon and drop /data.
            local_model = Path(tmp) / Path(self.model_path).name
            logger.info(
                f"[forward] staging MT checkpoint {self.model_path} "
                f"-> node-local {local_model}"
            )
            shutil.copy(self.model_path, local_model)

            procs, outs, logs, handles = [], [], [], []
            try:
                for i, chunk in enumerate(chunks):
                    if not chunk:
                        continue
                    src = Path(tmp) / f"src{i}.txt"
                    out = Path(tmp) / f"pred{i}.txt"
                    log = log_root / f"mt_shard{i}.log"
                    src.write_text("\n".join(smi_tokenize(p) for p in chunk) + "\n")
                    env = os.environ.copy()
                    env["PYTHONUNBUFFERED"] = (
                        "1"  # so the worker's output reaches the log live
                    )
                    if gpu:
                        env["CUDA_VISIBLE_DEVICES"] = devices[
                            i
                        ]  # each shard sees it as device 0
                    cmd = self._translate_cmd(str(local_model), src, out, gpu)
                    logger.info(
                        f"[forward] MT shard {i} on "
                        f"{'GPU ' + devices[i] if gpu else 'CPU'}: {len(chunk)} rxns "
                        f"-> log {log}"
                    )
                    fh = Path(log).open("w")
                    fh.write(
                        f"# cmd: {' '.join(cmd)}\n"
                        f"# CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '<unset>')}\n"
                    )
                    fh.flush()
                    # stderr merged into stdout so tracebacks land in the same log.
                    procs.append(
                        subprocess.Popen(
                            cmd, env=env, stdout=fh, stderr=subprocess.STDOUT
                        )
                    )
                    outs.append(out)
                    logs.append(log)
                    handles.append(fh)

                self._await_with_progress(procs, outs, logs, total=len(precursors))
            finally:
                for fh in handles:
                    fh.close()
            lines = [ln for o in outs for ln in o.read_text().splitlines()]

        # n_best lines per input, in row order across shards. Canonicalize the
        # whole flat set in parallel, then regroup into n_best-sized blocks.
        canon = canonicalize_many([smi_detokenize(line) for line in lines])
        grouped: List[List[str]] = []
        for i in range(len(precursors)):
            block = canon[i * self.n_best : (i + 1) * self.n_best]
            grouped.append([c for c in block if c is not None])
        return grouped


class T5ForwardModel(ForwardModel):
    """T5 forward model (HF ``T5ForConditionalGeneration``), as in the reference.

    Data-parallel across all visible GPUs: one model replica per device, the
    precursor list split into contiguous chunks, each chunk generated on its own
    GPU in a separate thread. Threads (not processes) because each owns a distinct
    model on a distinct device with no shared state, and CUDA kernel launches
    release the GIL so GPU work overlaps. On CPU / single GPU it's a plain loop.
    """

    def __init__(  # noqa: D107 - arguments documented in the class docstring
        self,
        model_path: str,
        beam_size: int = 5,
        batch_size: int = 256,
        max_length: int = 256,
    ):
        self.model_path = model_path
        self.beam_size = beam_size
        self.batch_size = batch_size
        self.max_length = max_length
        self._models: List = []  # one replica per device
        self._tokenizers: List = []

    def _ensure_loaded(self):
        if self._models:
            return
        import torch
        from transformers import AutoTokenizer, T5ForConditionalGeneration

        n_gpus = torch.cuda.device_count()
        devices = [f"cuda:{i}" for i in range(n_gpus)] if n_gpus else ["cpu"]
        logger.info(
            f"[forward] loading T5 forward model from {self.model_path} "
            f"on {len(devices)} device(s): {devices}"
        )
        for dev in devices:
            tok = AutoTokenizer.from_pretrained(self.model_path)
            model = T5ForConditionalGeneration.from_pretrained(self.model_path).to(dev)
            model.eval()
            self._models.append(model)
            self._tokenizers.append(tok)

    def _predict_chunk(
        self, precursors: List[str], model, tokenizer, position: int = 0
    ) -> List[List[str]]:
        """Generate for one chunk on the device where ``model`` lives."""
        import torch

        device = model.device
        grouped: List[List[str]] = []
        ctx = (
            torch.cuda.device(device)
            if device.type == "cuda"
            else contextlib.nullcontext()
        )
        with ctx:
            for start in tqdm.tqdm(
                range(0, len(precursors), self.batch_size),
                desc=f"forward[{device}]",
                position=position,
                leave=False,
            ):
                batch = precursors[start : start + self.batch_size]
                enc = tokenizer(
                    batch,
                    max_length=self.max_length,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                ).to(device)
                enc.pop("token_type_ids", None)
                with torch.no_grad():
                    output_ids = model.generate(
                        **enc,
                        max_length=self.max_length,
                        num_beams=self.beam_size,
                        num_return_sequences=self.beam_size,
                        early_stopping=True,
                    )
                decoded = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
                decoded = [s.replace(" ", "") for s in decoded]
                canon = canonicalize_many(decoded)
                for i in range(len(batch)):
                    block = canon[i * self.beam_size : (i + 1) * self.beam_size]
                    grouped.append([c for c in block if c is not None])
        return grouped

    def predict(self, precursors: List[str]) -> List[List[str]]:
        """Predict ranked products for each precursor set, order preserved."""
        if not precursors:
            return []
        self._ensure_loaded()
        n = len(self._models)
        if n == 1:
            return self._predict_chunk(precursors, self._models[0], self._tokenizers[0])

        from concurrent.futures import ThreadPoolExecutor

        import numpy as np

        # Contiguous split -> concatenating in order preserves row order.
        chunks = [[str(x) for x in c] for c in np.array_split(precursors, n)]

        def worker(i: int) -> List[List[str]]:
            return self._predict_chunk(
                chunks[i], self._models[i], self._tokenizers[i], position=i
            )

        with ThreadPoolExecutor(max_workers=n) as ex:
            results = list(ex.map(worker, range(n)))  # map preserves order
        return [g for chunk_result in results for g in chunk_result]

    def unload(self):
        """Release the loaded replicas and free their GPU memory."""
        import gc

        import torch

        self._models = []
        self._tokenizers = []
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _parse_mt_gpus(spec: Optional[str]) -> Optional[List[str]]:
    """Parse ``config.mt_gpus``: None -> auto, ""/"cpu"/"-1" -> [] (CPU),
    "0,2" -> ["0", "2"]."""
    if spec is None:
        return None
    spec = spec.strip().lower()
    if spec in {"", "cpu", "-1"}:
        return []
    return [tok.strip() for tok in spec.split(",") if tok.strip()]


def build_forward_model(
    config, fm_type: Optional[str] = None, fm_path: Optional[str] = None
) -> ForwardModel:
    """Construct a retro forward model.

    ``fm_type``/``fm_path`` default to the single-model ``config.forward_model_type``
    /``forward_model_path`` fields; the runner passes them explicitly to run T5
    and the Molecular Transformer in one pass.
    """
    fm_type = fm_type or config.forward_model_type
    fm_path = fm_path or config.forward_model_path
    if not fm_path:
        raise ValueError("a forward model path is required for retrosynthesis eval")
    kind = fm_type.lower()
    if kind in {"molecular_transformer", "mt", "onmt"}:
        return MolecularTransformerForwardModel(
            fm_path,
            beam_size=config.forward_beam_size,
            mt_python=config.mt_python,
            gpus=_parse_mt_gpus(config.mt_gpus),
            # log_dir left as default (node-local) on purpose: worker logs must
            # not live on the PVC, whose drop under MT load wedges the workers.
        )
    if kind == "t5":
        return T5ForwardModel(fm_path, beam_size=config.forward_beam_size)
    raise ValueError(f"Unknown forward model type: {fm_type!r}")
