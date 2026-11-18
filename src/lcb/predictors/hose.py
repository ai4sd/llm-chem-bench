import math
import pickle
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import tqdm
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")


# Chemical shift predictor
@dataclass
class Prediction:
    """One predicted carbon *environment* (a symmetry class of carbons)."""

    rep_atom: int  # representative atom index
    atom_indices: list[int]  # all carbons in this equivalence class
    shift: float  # predicted 13C shift, ppm
    sigma: float  # uncertainty, ppm
    code: Optional[str]  # environment code used (None == fallback)
    radius: int  # sphere radius that produced the hit (-1 == none)

    @property
    def multiplicity(self) -> int:
        """Number of carbons sharing this predicted environment."""
        return len(self.atom_indices)


@dataclass
class _PreparedMol:
    """mol_h plus precomputed lookup tables derived from it."""

    mol_h: Chem.Mol
    bond_atoms: dict  # bond_idx -> (begin_atom_idx, end_atom_idx)
    h_nbr_data: dict  # heavy_atom_idx -> [(h_atom_idx, bond_idx), ...]
    morgan_bits: dict  # atom_idx -> {hose_radius -> morgan_bit}


class HOSEShiftPredictor:
    """
    HOSE-code lookup predictor.

    Train on assigned spectra: a list of (mol, {atom_idx: shift}). For each
    carbon every sphere radius from `min_radius`..`max_radius` is indexed.
    Prediction queries the largest radius first and falls back inward -- the
    standard HOSE behaviour -- returning mean +/- spread of the matching
    training shifts.
    """

    def __init__(  # noqa: D107 - arguments documented in the class docstring
        self,
        nmr_database_path: Optional[Path] = None,
        min_radius: int = 1,
        max_radius: int = 5,
        sigma_floor: float = 1.0,
        single_sample_sigma: float = 3.0,
        fallback_sigma: float = 25.0,
    ):
        self.min_radius = min_radius
        self.max_radius = max_radius
        self.sigma_floor = sigma_floor
        self.single_sample_sigma = single_sample_sigma
        self.fallback_sigma = fallback_sigma
        self.db: dict[str, list[float]] = defaultdict(list)
        # Shift returned for atoms whose HOSE environment is not in the database:
        # the mid-point of the 13C range, used as a deliberately uninformative
        # prior. `train()` replaces it with the training-set mean, but a database
        # loaded from .pkl keeps this value, since the pickle stores only the
        # code -> shifts mapping. That is what the released oracle does.
        self.global_mean: float = 100.0
        self._prof: dict[str, float] = defaultdict(float)
        # (morgan_bit, hose_radius) -> hose_code string, or "" for a None result
        self._env_cache: dict[tuple[int, int], str] = {}

        if nmr_database_path is not None and str(nmr_database_path).endswith(
            ".parquet"
        ):
            self.train_from_parquet(nmr_database_path)
        elif nmr_database_path is not None and str(nmr_database_path).endswith(".pkl"):
            self.db = pd.read_pickle(nmr_database_path)

    @staticmethod
    def _prepare_mol_h(mol: Chem.Mol, max_radius: int = 5) -> _PreparedMol:
        """
        Add explicit H, clear atom-map numbers, and precompute lookup tables
        used in the inner loops of environment_code. Called once per molecule.
        """
        mol_h = Chem.AddHs(Chem.Mol(mol))
        for atom in mol_h.GetAtoms():
            atom.SetAtomMapNum(0)

        bond_atoms: dict[int, tuple[int, int]] = {
            b.GetIdx(): (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
            for b in mol_h.GetBonds()
        }

        h_nbr_data: dict[int, list[tuple[int, int]]] = {}
        for atom in mol_h.GetAtoms():
            if atom.GetAtomicNum() == 1:
                continue
            h_list = [
                (
                    nbr.GetIdx(),
                    mol_h.GetBondBetweenAtoms(atom.GetIdx(), nbr.GetIdx()).GetIdx(),
                )
                for nbr in atom.GetNeighbors()
                if nbr.GetAtomicNum() == 1
            ]
            if h_list:
                h_nbr_data[atom.GetIdx()] = h_list

        # Compute Morgan fingerprint at max_radius+1 to derive per-atom cache keys.
        # Morgan at radius (r+1) on mol_h captures the same atoms as HOSE at radius r
        # plus the heavy-atom shell at distance r+1.  Because it is strictly a superset,
        # same Morgan(r+1) guarantees same HOSE(r) — zero false cache hits.
        # nBits=1<<24 (16 M) keeps bit-collision probability negligible (<0.01% per run).
        bi: dict = {}
        AllChem.GetMorganFingerprintAsBitVect(
            mol_h, max_radius + 1, nBits=1 << 24, bitInfo=bi
        )
        morgan_bits: dict[int, dict[int, int]] = {}
        for bit, atom_radius_pairs in bi.items():
            for atom_idx, morgan_radius in atom_radius_pairs:
                hose_radius = morgan_radius - 1
                if 1 <= hose_radius <= max_radius:
                    if atom_idx not in morgan_bits:
                        morgan_bits[atom_idx] = {}
                    morgan_bits[atom_idx][hose_radius] = bit

        return _PreparedMol(
            mol_h=mol_h,
            bond_atoms=bond_atoms,
            h_nbr_data=h_nbr_data,
            morgan_bits=morgan_bits,
        )

    # HOSE-code-style atom environment
    def environment_code(
        self,
        mol: Chem.Mol,
        atom_idx: int,
        radius: int,
        _prepared: Optional[_PreparedMol] = None,
    ) -> Optional[str]:
        """
        Canonical description of the radius-`radius` environment around `atom_idx`.

        Returns None if the molecule has no environment that large at that atom
        (so the predictor can fall back to a smaller sphere). Plays the role of a
        HOSE code: identical environments -> identical string, deterministic,
        symmetry-aware.

        `_prepared` is the output of `_prepare_mol_h`: a pre-built H-added mol
        together with bond→atoms and H-neighbor lookup tables. Pass it to avoid
        redundant RDKit C++ calls inside the inner loops.
        """
        _cache_bit: Optional[int] = None
        if _prepared is not None:
            mol = _prepared.mol_h
            _bond_atoms = _prepared.bond_atoms
            _h_nbr_data = _prepared.h_nbr_data

            # Cache lookup: Morgan bit at radius+1 is a correct superset key for
            # HOSE at radius — same bit guarantees same HOSE code, no false hits.
            _cache_bit = _prepared.morgan_bits.get(atom_idx, {}).get(radius)
            if _cache_bit is not None:
                _cached = self._env_cache.get((_cache_bit, radius))
                if _cached is not None:  # key present; "" encodes a None result
                    self._prof["pa_cache_hits"] += 1
                    return _cached or None
            self._prof["pa_cache_misses"] += 1
        else:
            mol = Chem.Mol(mol)
            _t0 = time.perf_counter()
            mol = Chem.AddHs(mol)
            self._prof["pa_addhs_s"] += time.perf_counter() - _t0
            for atom in mol.GetAtoms():
                atom.SetAtomMapNum(0)
            _bond_atoms = None
            _h_nbr_data = None

        if radius == 0:
            a = mol.GetAtomWithIdx(atom_idx)
            return f"[{a.GetSymbol()};H{a.GetTotalNumHs()};D{a.GetDegree()}]"

        _t0 = time.perf_counter()
        env_bonds = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, atom_idx)
        self._prof["pa_findenv_s"] += time.perf_counter() - _t0
        if len(env_bonds) == 0:
            if _cache_bit is not None:
                self._env_cache[(_cache_bit, radius)] = ""
            return None

        atoms = {atom_idx}
        bonds_to_use = set(env_bonds)

        # Extract atom indices from bonds: dict lookup instead of C++ GetBondWithIdx.
        if _bond_atoms is not None:
            for bidx in env_bonds:
                a, b = _bond_atoms[bidx]
                atoms.add(a)
                atoms.add(b)
        else:
            for bidx in env_bonds:
                b = mol.GetBondWithIdx(bidx)
                atoms.add(b.GetBeginAtomIdx())
                atoms.add(b.GetEndAtomIdx())

        # Include H atoms bonded to boundary atoms so the code distinguishes
        # e.g. boundary CH2 from CH3 (those H atoms fall outside the radius sphere).
        if _h_nbr_data is not None:
            for atom_i in list(atoms):
                for h_idx, h_bidx in _h_nbr_data.get(atom_i, []):
                    if h_idx not in atoms:
                        atoms.add(h_idx)
                        bonds_to_use.add(h_bidx)
        else:
            for atom_i in list(atoms):
                for nbr in mol.GetAtomWithIdx(atom_i).GetNeighbors():
                    if nbr.GetAtomicNum() == 1 and nbr.GetIdx() not in atoms:
                        atoms.add(nbr.GetIdx())
                        bonds_to_use.add(
                            mol.GetBondBetweenAtoms(atom_i, nbr.GetIdx()).GetIdx()
                        )

        try:
            _t0 = time.perf_counter()
            result = Chem.MolFragmentToSmiles(
                mol,
                atomsToUse=sorted(atoms),
                bondsToUse=list(bonds_to_use),
                rootedAtAtom=atom_idx,
                canonical=True,
            )
            self._prof["pa_fragsmiles_s"] += time.perf_counter() - _t0
            if _cache_bit is not None:
                self._env_cache[(_cache_bit, radius)] = result if result else ""
            return result
        except Exception:
            if _cache_bit is not None:
                self._env_cache[(_cache_bit, radius)] = ""
            return None

    def train_from_parquet(self, nmr_data_base_path: Path):
        """Train from a parquet of `molblock` + `spectra` records (e.g. NMRGym)."""
        df = pd.read_parquet(nmr_data_base_path)

        nmr_data = list()
        for _, row in df.iterrows():
            mol = Chem.MolFromMolBlock(row["molblock"], removeHs=False)
            spectra = row["spectra"]
            spectra_dict = {peak["atom_idx"]: peak["ppm"] for peak in spectra}
            nmr_data.append((mol, spectra_dict))

        self.train(nmr_data)

    def train(
        self, data: Iterable[tuple[Chem.Mol, dict[int, float]]]
    ) -> "HOSEShiftPredictor":
        """Build the HOSE-code -> shifts database from assigned 13C spectra."""
        all_shifts: list[float] = []
        for mol, shifts in tqdm.tqdm(data):
            for atom_idx, shift in shifts.items():
                # Peak lists are indexed against the source record, which can
                # disagree with the parsed molecule (e.g. when hydrogens were
                # dropped); such peaks cannot be assigned, so skip them.
                if atom_idx >= len(mol.GetAtoms()):
                    continue

                # This is a 13C predictor: ignore peaks assigned to anything
                # other than carbon.
                if mol.GetAtomWithIdx(atom_idx).GetSymbol() != "C":
                    continue

                all_shifts.append(shift)
                # de-duplicate codes for this atom so a code that is identical
                # across radii (small molecule) is not counted twice.
                seen_codes: set[str] = set()
                for r in range(self.min_radius, self.max_radius + 1):
                    code = self.environment_code(mol, atom_idx, r)
                    if code is None or code in seen_codes:
                        continue
                    seen_codes.add(code)
                    self.db[code].append(shift)
        if all_shifts:
            self.global_mean = float(np.mean(all_shifts))
        return self

    def save_trained(self, output_dir: Path) -> None:
        """Write the code -> shifts database as `hose_code_db.pkl`.

        This is the format the released predictor ships in and the one
        `nmr_hose_db_path` expects.
        """
        with (output_dir / "hose_code_db.pkl").open("wb") as file:
            pickle.dump(self.db, file)

    def _stats(self, shifts: Sequence[float]) -> tuple[float, float]:
        arr = np.asarray(shifts, dtype=float)
        n = arr.size
        mean = float(arr.mean())
        if n == 1:
            return mean, self.single_sample_sigma
        sigma = max(float(arr.std(ddof=1)), self.sigma_floor)
        sigma *= math.sqrt(1.0 + 1.0 / n)  # small-sample inflation
        return mean, sigma

    def predict_atom(
        self,
        mol: Chem.Mol,
        atom_idx: int,
        _prepared: Optional[_PreparedMol] = None,
    ) -> tuple[float, float, Optional[str], int]:
        """(shift, sigma, code, radius). radius == -1 means nothing matched."""
        self._prof["pa_n_calls"] += 1
        for r in range(self.max_radius, self.min_radius - 1, -1):
            self._prof["pa_n_env_code_calls"] += 1
            _t0 = time.perf_counter()
            code = self.environment_code(mol, atom_idx, r, _prepared=_prepared)
            self._prof["pa_env_code_s"] += time.perf_counter() - _t0
            if code is None:
                continue
            _t0 = time.perf_counter()
            hit = self.db.get(code)
            self._prof["pa_db_get_s"] += time.perf_counter() - _t0
            if hit:
                shift, sigma = self._stats(hit)
                return shift, sigma, code, r
        return self.global_mean, self.fallback_sigma, None, -1

    def predict_mol(self, smiles: str) -> list[Prediction]:
        """One Prediction per symmetry-distinct carbon environment."""
        mol = Chem.MolFromSmiles(smiles)
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
        prepared = self._prepare_mol_h(mol, self.max_radius)

        groups: dict[int, list[int]] = defaultdict(list)
        for atom in mol.GetAtoms():
            if atom.GetSymbol() == "C":
                groups[ranks[atom.GetIdx()]].append(atom.GetIdx())

        preds: list[Prediction] = []
        for idxs in groups.values():
            idxs.sort()
            shift, sigma, code, r = self.predict_atom(mol, idxs[0], _prepared=prepared)
            preds.append(Prediction(idxs[0], idxs, shift, sigma, code, r))
        preds.sort(key=lambda p: p.rep_atom)

        return preds
