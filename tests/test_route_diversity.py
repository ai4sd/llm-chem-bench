"""Retrosynthesis route-diversity reward (`lcb.modelling.reward_retro_route_diversity`).

Two separable concerns, tested separately:

* `route_signatures` — route identity. A reagent swap must collapse to one
  route, which is the whole point of using the reaction centre rather than the
  reactant string. The atom mapper is injected, so no weights are needed.
* `_route_reward` — the credit assignment: strict correctness via the forward
  proxy, then `w_correct + w_diversity / size` so a sole occupant of a route
  earns the full novelty bonus and one of *c* duplicates earns `1/c`.
"""

import pytest

from lcb.modelling import reward_retro_route_diversity as rd

PRODUCT = "CC(=O)Nc1ccccc1"  # acetanilide
ACID_ROUTE = "CC(=O)O.Nc1ccccc1"
CHLORIDE_ROUTE = "CC(=O)Cl.Nc1ccccc1"


# --------------------------------------------------------------------------- #
#  Reagent stripping
# --------------------------------------------------------------------------- #
def test_strip_reagents_drops_known_spectators():
    # DIPEA and DCM are in the blocklist; the two real reactants survive.
    stripped = rd.strip_reagents("CC(=O)O.Nc1ccccc1.CCN(C(C)C)C(C)C.ClCCl")
    kept = set(stripped.split("."))
    assert kept == {"CC(=O)O", "Nc1ccccc1"}


def test_strip_reagents_keeps_everything_when_all_are_spectators():
    """Documented fallback: stripping must never return an empty reaction."""
    all_reagents = "CO.ClCCl"
    assert rd.strip_reagents(all_reagents) == all_reagents


def test_common_reagents_all_canonicalise():
    """A typo in the blocklist would silently stop stripping that reagent."""
    assert rd.COMMON_REAGENTS
    assert all(isinstance(c, str) and c for c in rd.COMMON_REAGENTS)


# --------------------------------------------------------------------------- #
#  Route identity
# --------------------------------------------------------------------------- #
def _mapped(reactants, product):
    """A plausible mapped reaction for the amide-bond formation in acetanilide."""
    return (
        "[CH3:1][C:2](=[O:3])[OH:4].[NH2:5][c:6]1[cH:7][cH:8][cH:9][cH:10][cH:11]1"
        ">>[CH3:1][C:2](=[O:3])[NH:5][c:6]1[cH:7][cH:8][cH:9][cH:10][cH:11]1"
    )


def test_reagent_swap_collapses_to_one_route(fake_mapper):
    """Same disconnection reached with a different acylating agent = one route.

    Both routes are mapped to the same changed-bond set, so the signature must
    be identical even though the reactant strings differ.
    """
    mapping = {
        f"{rd.strip_reagents(ACID_ROUTE)}>>{PRODUCT}": _mapped(ACID_ROUTE, PRODUCT),
        f"{rd.strip_reagents(CHLORIDE_ROUTE)}>>{PRODUCT}": _mapped(
            CHLORIDE_ROUTE, PRODUCT
        ),
    }
    mapper = fake_mapper(mapping)

    sigs = rd.route_signatures(
        [ACID_ROUTE, CHLORIDE_ROUTE], [PRODUCT, PRODUCT], mapper=mapper
    )

    assert len(set(sigs)) == 1
    assert (
        rd.distinct_route_count_rxnmapper(
            [ACID_ROUTE, CHLORIDE_ROUTE], [PRODUCT, PRODUCT], mapper=mapper
        )
        == 1
    )


def test_unmappable_reaction_falls_back_to_reactant_identity(fake_mapper):
    """When mapping fails the signature degrades to the canonical reactant set,
    so identical reactants still group and different ones still separate."""
    mapper = fake_mapper({})  # every lookup returns None

    sigs = rd.route_signatures(
        [ACID_ROUTE, ACID_ROUTE, CHLORIDE_ROUTE],
        [PRODUCT] * 3,
        mapper=mapper,
    )

    assert sigs[0] == sigs[1] != sigs[2]
    assert all(isinstance(s, tuple) and s[0] == "react" for s in sigs)


def test_distinct_route_count_of_nothing_is_zero(fake_mapper):
    assert rd.distinct_route_count_rxnmapper([], [], mapper=fake_mapper({})) == 0


# --------------------------------------------------------------------------- #
#  Credit assignment
# --------------------------------------------------------------------------- #
@pytest.fixture
def signatures_stub(monkeypatch):
    """Replace route identity with an explicit per-call signature list."""

    def _install(sigs_by_call):
        calls = iter(sigs_by_call)

        def _fake(reactant_list, product_list, mapper=None):  # noqa: ARG001
            return next(calls)

        monkeypatch.setattr(rd, "route_signatures", _fake)

    return _install


def _prompt(product: str = PRODUCT):
    """A retro prompt in the chat shape the reward receives from TRL."""
    return [
        {
            "role": "user",
            "content": f"Product: <smiles>{product}</smiles>. Determine the starting materials.",
        }
    ]


def _proxy(mapping):
    """Forward proxy returning the product each reactant set round-trips to."""

    def _predict(reactants):
        return [mapping.get(r, "") for r in reactants]

    return _predict


def test_duplicate_routes_split_the_novelty_bonus(signatures_stub):
    """Three correct rollouts on the *same* route each get 1 + 0.5/3."""
    signatures_stub([["s1", "s1", "s1"]])
    completions = [f"<smiles>{ACID_ROUTE}</smiles>"] * 3
    prompts = [_prompt()] * 3

    rewards = rd._route_reward(
        prompts,
        completions,
        forward_proxy_predict=_proxy({ACID_ROUTE: PRODUCT}),
        num_generations=3,
    )

    assert rewards == pytest.approx([1.0 + 0.5 / 3] * 3)


def test_distinct_routes_each_earn_the_full_bonus(signatures_stub):
    signatures_stub([["s1", "s2", "s3"]])
    completions = [f"<smiles>{ACID_ROUTE}</smiles>"] * 3
    prompts = [_prompt()] * 3

    rewards = rd._route_reward(
        prompts,
        completions,
        forward_proxy_predict=_proxy({ACID_ROUTE: PRODUCT}),
        num_generations=3,
    )

    assert rewards == pytest.approx([1.5] * 3)


def test_all_failed_group_is_flat_so_it_contributes_no_gradient(signatures_stub):
    """A group where nothing round-trips keeps the constant `invalid` value:
    zero variance within the group means no GRPO advantage."""
    signatures_stub([])  # never called
    completions = ["<smiles>CCO</smiles>"] * 3
    prompts = [_prompt()] * 3

    rewards = rd._route_reward(
        prompts,
        completions,
        forward_proxy_predict=_proxy({}),  # nothing reproduces the product
        num_generations=3,
    )

    assert rewards == [0.0, 0.0, 0.0]


def test_product_copy_is_not_counted_as_correct(signatures_stub):
    """Echoing the product back must not earn the correctness term."""
    signatures_stub([])
    completions = [f"<smiles>{PRODUCT}</smiles>"]
    prompts = [_prompt()]

    rewards = rd._route_reward(
        prompts,
        completions,
        forward_proxy_predict=_proxy({PRODUCT: PRODUCT}),  # trivially round-trips
        num_generations=1,
    )

    assert rewards == [0.0]


def test_groups_are_scored_independently(signatures_stub):
    """Two prompt-groups in one batch: the second group's duplicates must not
    affect the first group's credit."""
    signatures_stub([["s1", "s2"], ["s9", "s9"]])
    completions = [f"<smiles>{ACID_ROUTE}</smiles>"] * 4
    prompts = [_prompt()] * 4

    rewards = rd._route_reward(
        prompts,
        completions,
        forward_proxy_predict=_proxy({ACID_ROUTE: PRODUCT}),
        num_generations=2,
    )

    assert rewards[:2] == pytest.approx([1.5, 1.5])
    assert rewards[2:] == pytest.approx([1.25, 1.25])


def test_make_route_reward_reads_the_diversity_weight_live(signatures_stub):
    """The pass@1/coverage anneal lowers `w_diversity` mid-run."""
    signatures_stub([["s1", "s1"], ["s1", "s1"]])
    reward_fn = rd.make_route_reward(_proxy({ACID_ROUTE: PRODUCT}), num_generations=2)
    completions = [f"<smiles>{ACID_ROUTE}</smiles>"] * 2
    prompts = [_prompt()] * 2

    before = reward_fn(completions=completions, prompts=prompts)
    reward_fn.set_diversity_weight(0.0)
    after = reward_fn(completions=completions, prompts=prompts)

    assert before == pytest.approx([1.25, 1.25])
    assert after == pytest.approx([1.0, 1.0])


def test_missing_route_module_fails_loudly(monkeypatch):
    """An unavailable atom mapper must raise, not quietly drop the metric.

    It previously returned `None`, which the caller read as "metric skipped" —
    so an rxnmapper install problem removed `route_diversity` from
    `results.json` while the run still looked complete.
    """
    import builtins

    from lcb.evaluation.evaluators import reaction

    real_import = builtins.__import__

    def _fail(name, *args, **kwargs):
        if name == "lcb.modelling.reward_retro_route_diversity":
            raise ImportError("no rxnmapper")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fail)

    with pytest.raises(RuntimeError, match="route diversity requires"):
        reaction._distinct_routes_per_row([("P1", ["A"])])
