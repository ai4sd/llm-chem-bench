"""BiMCA protein-ligand affinity oracle.

Needs the released checkpoint directory (`model_params.json`, a `.ckpt` and the
SMILES language), so it is gated on `LCB_BIMCA_CKPT`:

    LCB_BIMCA_CKPT=/path/to/bimca_20M_long pytest -m needs_ckpt

The pre-refactor version of this file also carried a "performance" test that
computed Pearson/MAE over **two** data points and asserted `mae < 10` and
`pearson > 0`; with n=2 Pearson is +-1 by construction and the MAE bound passes
for a randomly initialised model, so it has been dropped rather than ported.
Oracle accuracy belongs in the paper's held-out evaluation, not here.
"""

from typing import List

import pytest
from conftest import ckpt_or_skip

from lcb.modelling.oracle_binding import create_reward_function

SMILES = [
    "COc1ccc(cc1OC(F)(F)F)-c1nc(c2CCO[C@H](C)Cn12)-c1cc(C)nc(C)c1",
    "CCC(C)(O)c1ccnc(O[C@@H]2CC[C@@H](C)N(C2)C(=O)c2ccccc2-n2nccn2)c1",
]
PROTEINS = [
    "MGSLLALLALLLLWGAVAEGPAKKVLTLEGDLVLGGLFPVHQKGGPAEDCGPVNEHRGIQRLEAMLFALDRIN"
    "RDPHLLPGVRLGAHILDSCSKDTHALEQALDFVRASLSRGADGSRHICPDGSYATHGDAPTAITGVIGGSYSD"
    "VSIQVANLLRLFQIPQISYASTSAKLSDKSRYDYFARTVPPDFFQAKAMAEILRFFNWTYVSTVASEGDYGET"
    "GIEAFELEARARNICVATSEKVGRAMSRAAFEGVVRALLQKPSARVAVLFTRSEDARELLAASQRLNASFTWV"
    "ASDGWGALESVVAGSEGAAEGAITIELASYPISDFASYFQSLDPWNNSRNPWFREFWEQRFRCSFRQRDCAAH"
    "SLRAVPFEQESKIMFVVNAVYAMAHALHNMHRALCPNTTRLCDAMRPVNGRRLYKDFVLNVKFDAPFRPADTH"
    "NEVRFDRFGDGIGRYNIFTYLRAGSGRYRYQKVGYWAEGLTLDTSLIPWASPSAGPLPASRCSEPCLQNEVKS"
    "VQPGEVCCWLCIPCQPYEYRLDEFTCADCGLGYWPNASLTGCFELPQEYIRWGDAWAVGPVTIACLGALATLF"
    "VLGVFVRHNATPVVKASGRELCYILLGGVFLCYCMTFIFIAKPSTAVCTLRRLGLGTAFSVCYSALLTKTNRI"
    "ARIFGGAREGAQRPRFISPASQVAICLALISGQLLIVVAWLVVEAPGTGKETAPERREVVTLRCNHRDASMLG"
    "SLAYNVLLIALCTLYAFKTRKCPENFNEAKFIGFTMYTTCIIWLAFLPIFYVTSSDYRVQTTTMCVSVSLSGS"
    "VVLGCLFAPKLHIILFQPQKNVVSHRAPTSRFGSAAARASSSLGQGSGSQFVPTVCNGREVVDSTTSSL",
    "MSGTKLEDSPPCRNWSSASELNETQEPFLNPTDYDDEEFLRYLWREYLHPKEYEWVLIAGYIIVFVVALIGNV"
    "LVCVAVWKNHHMRTVTNYFIVNLSLADVLVTITCLPATLVVDITETWFFGQSLCKVIPYLQTVSVSVSVLTLS"
    "CIALDRWYAICHPLMFKSTAKRARNSIVIIWIVSCIIMIPQAIVMECSTVFPGLANKTTLFTVCDERWGGEIY"
    "PKMYHICFFLVTYMAPLCLMVLAYLQIFRKLWCRQIPGTSSVVQRKWKPLQPVSQPRGPGQPTKSRMSAVAAE"
    "IKQIRARRKTARMLMIVLLVFAICYLPISILNVLKRVFGMFAHTEDRETVYAWFTFSHWLVYANSAANPIIYN"
    "FLSGKFREEFKAAFSCCCLGVHHRQEDRLTRGRTSTESRKSLTTQISNFDNISKLSEQVVLTSISTLPAANGA"
    "GPLQNW",
]


@pytest.mark.needs_ckpt
def test_protein_ligand_oracle_returns_positive_affinities():
    reward_fn = create_reward_function(model_path=ckpt_or_skip("LCB_BIMCA_CKPT"))

    result = reward_fn(smiles=SMILES, proteins=PROTEINS)

    assert isinstance(result, List)
    assert len(result) == len(SMILES)
    assert all(isinstance(x, float) for x in result)
    assert all(x > 0 for x in result)


@pytest.mark.needs_ckpt
def test_protein_ligand_oracle_pairs_ligand_with_its_own_protein():
    """Scoring a pair alone must equal scoring it inside a batch.

    This is what catches a ligand/protein misalignment in the batched path,
    which would otherwise look like plausible-but-wrong affinities.
    """
    reward_fn = create_reward_function(model_path=ckpt_or_skip("LCB_BIMCA_CKPT"))

    batched = reward_fn(smiles=SMILES, proteins=PROTEINS)
    singly = [reward_fn(smiles=[s], proteins=[p])[0] for s, p in zip(SMILES, PROTEINS)]

    for one, many in zip(singly, batched):
        assert abs(one - many) < 1e-3
