"""Shared fixtures and test doubles.

The suite runs on CPU with no model checkpoints, no network and no binary
fixtures: every input is built in-test. The doubles below stand in for the
pieces that would otherwise need weights — a forward-reaction model, an atom
mapper and the HOSE-code shift predictor — by implementing only the small
interface the code under test actually calls.

Tests that need an oracle checkpoint are marked `needs_ckpt` and read their
paths from `LCB_BIMCA_CKPT` / `LCB_DFR_CKPT`; they skip when unset.
"""

import importlib.util
import sys
import types
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd
import pytest
from rdkit import RDLogger

# `lcb.modelling.reward_fwd_react_center` imports RXNMapper at module scope, so
# the reward modules cannot be imported at all without the `rxnmapper` package —
# even though every test here injects its own `mapper=` double and none of them
# constructs an RXNMapper. When the package is absent we register a stub so the
# pure reward logic is still exercised; where it is installed (CI runs the full
# dependency set) the real import path is used instead. Constructing the stub
# class raises, so a test that genuinely needs the mapper fails loudly rather
# than silently scoring against a fake.
if importlib.util.find_spec("rxnmapper") is None:  # pragma: no cover - env dependent
    _stub = types.ModuleType("rxnmapper")

    class _MissingRXNMapper:
        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "rxnmapper is not installed; inject a mapper via the `mapper=` "
                "argument or install the package to exercise the real mapper."
            )

    _stub.RXNMapper = _MissingRXNMapper
    sys.modules.setdefault("rxnmapper", _stub)


@pytest.fixture(autouse=True)
def _silence_rdkit():
    """Keep RDKit's parse errors out of the test output."""
    RDLogger.DisableLog("rdApp.*")
    yield
    RDLogger.EnableLog("rdApp.*")


class FakeForwardModel:
    """Minimal stand-in for a forward-reaction model.

    `evaluate_reaction_retro` only ever calls `.predict(list[str])` and expects
    a ranked list of product SMILES per input, so that is all this provides.
    Construct with a mapping from precursor SMILES to predicted products;
    anything unmapped predicts nothing.
    """

    def __init__(
        self,
        products: Optional[Dict[str, List[str]]] = None,
        default: Optional[List[str]] = None,
    ):
        self.products = products or {}
        self.default = default if default is not None else []
        self.calls: List[List[str]] = []

    def predict(self, precursors: Sequence[str]) -> List[List[str]]:
        """Return the configured products for each precursor set, in order."""
        self.calls.append(list(precursors))
        return [list(self.products.get(p, self.default)) for p in precursors]


@pytest.fixture
def fake_forward_model():
    """Factory for `FakeForwardModel` (see its docstring)."""
    return FakeForwardModel


def make_mapper(mapping: Optional[Dict[str, Optional[str]]] = None):
    """Build a stand-in for RXNMapper's batched mapping callable.

    The reward functions accept a `mapper=` argument precisely so the atom
    mapper can be injected; this returns the configured mapped reaction for
    each input and `None` (the "mapping failed" signal) for anything else.
    """
    mapping = mapping or {}

    def _map(rxns: Sequence[str]) -> List[Optional[str]]:
        return [mapping.get(r) for r in rxns]

    return _map


@pytest.fixture
def fake_mapper():
    """Factory for an injectable atom-mapper double."""
    return make_mapper


class FakeHosePredictor:
    """Stand-in for `HOSEShiftPredictor` returning canned predictions.

    Keyed by canonical SMILES so a test can hand the NMR reward an exact
    spectrum for the ground truth and a deliberately wrong one for a
    candidate, with no `hose_code_db.pkl` involved.
    """

    def __init__(self, spectra: Dict[str, List[tuple]], sigma: float = 2.0):
        # spectra: canonical smiles -> [(shift, multiplicity), ...]
        self.spectra = spectra
        self.sigma = sigma
        self.global_mean = 100.0
        self.fallback_sigma = 25.0

    def predict_mol(self, smiles):
        """Return one `Prediction` per carbon environment of `smiles`.

        Matches the real signature, which takes a SMILES string; lookups are
        keyed on the canonical form so callers may pass any equivalent spelling.
        """
        from rdkit import Chem

        from lcb.predictors.hose import Prediction

        mol = Chem.MolFromSmiles(smiles)
        smiles = Chem.MolToSmiles(mol) if mol is not None else smiles
        out = []
        for i, (shift, mult) in enumerate(self.spectra.get(smiles, [])):
            out.append(
                Prediction(
                    rep_atom=i,
                    atom_indices=tuple(range(i, i + mult)),
                    shift=float(shift),
                    sigma=self.sigma,
                    code=f"fake-{i}",
                    radius=3,
                )
            )
        return out


@pytest.fixture
def fake_hose_predictor():
    """Factory for `FakeHosePredictor` (see its docstring)."""
    return FakeHosePredictor


@pytest.fixture
def write_parquet(tmp_path):
    """Write a dataframe to `tmp_path/<name>.parquet` and return the path."""

    def _write(name: str, df: pd.DataFrame) -> Path:
        path = tmp_path / f"{name}.parquet"
        df.to_parquet(path, index=False)
        return path

    return _write


def user_msg(content: str, eval_func: Optional[str] = None) -> List[dict]:
    """A one-turn chat prompt in the format the harness reads."""
    msg = {"role": "user", "content": content}
    if eval_func is not None:
        msg["eval_func"] = eval_func
    return [msg]


def chat(prompt: str, answer: str, eval_func: Optional[str] = None) -> List[dict]:
    """A user+assistant pair in the training record format."""
    first = {"role": "user", "content": prompt}
    if eval_func is not None:
        first["eval_func"] = eval_func
    return [first, {"role": "assistant", "content": answer}]


def ckpt_or_skip(env_var: str) -> Path:
    """Return the checkpoint path in `env_var`, or skip the test."""
    import os

    raw = os.environ.get(env_var)
    if not raw:
        pytest.skip(f"set {env_var} to run this test")
    path = Path(raw)
    if not path.exists():
        pytest.skip(f"{env_var}={path} does not exist")
    return path


@pytest.fixture
def loguru_messages():
    """Collect loguru records emitted during a test.

    `caplog` only sees stdlib logging and `capfd` does not intercept loguru's
    pre-bound stderr sink, so a test that asserts on a warning has to install
    its own sink.
    """
    from loguru import logger

    messages: List[str] = []
    sink_id = logger.add(messages.append, level="WARNING")
    try:
        yield messages
    finally:
        logger.remove(sink_id)
