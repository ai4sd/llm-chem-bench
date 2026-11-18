"""Reward dispatch (`lcb.utils.split_by_task`).

Every GRPO reward call goes through this: it partitions a mixed batch by the
`task` key on each prompt's first message and assembles exactly the keyword
arguments that task's reward function takes. The returned `indices` are what the
trainer uses to scatter per-task rewards back into batch order, so a bug here
awards one prompt's reward to another.

The branches initialise their extra lists when the per-task dict still has its
two starting keys (`completions`, `indices`), so the tests below put **several
items of each task in one interleaved batch** — that is the shape that would
break if the initialisation idiom ever went wrong.
"""

import pytest

from lcb.utils import split_by_task

DESIRED = {"mw": 200, "fg": ["Amine"], "affinity": 7.0, "fragment": None}


def prompt(task, **extra):
    msg = {"role": "user", "content": f"prompt for {task}", "task": task}
    msg.update(extra)
    return [msg]


def test_every_task_branch_in_one_interleaved_batch():
    prompts = [
        prompt("smiles_eval"),
        prompt("retro"),
        prompt("mqc"),
        prompt("forward_eval"),
        prompt("nmr_eval"),
        prompt("mol_gen_affinity", protein="MSEQ", desired_properties=DESIRED),
        # second round, same order, to exercise the append path
        prompt("smiles_eval"),
        prompt("retro"),
        prompt("mqc"),
        prompt("forward_eval"),
        prompt("nmr_eval"),
        prompt("mol_gen_affinity", protein="MSEQ2", desired_properties=DESIRED),
    ]
    completions = [f"c{i}" for i in range(len(prompts))]
    ground_truths = [f"g{i}" for i in range(len(prompts))]
    completion_ids = [[i] for i in range(len(prompts))]

    tasks = split_by_task(prompts, completions, ground_truths, completion_ids)

    assert set(tasks) == {
        "smiles_eval",
        "retro",
        "mqc",
        "forward_eval",
        "nmr_eval",
        "mol_gen_affinity",
    }
    # Each task saw both of its prompts, and the indices point back at them.
    for task, content in tasks.items():
        assert len(content["completions"]) == 2, task
        assert len(content["indices"]) == 2, task
        for idx, completion in zip(content["indices"], content["completions"]):
            assert completions[idx] == completion

    # Per-task keyword sets: exactly what each reward function accepts.
    assert set(tasks["smiles_eval"]) == {"completions", "indices", "ground_truth"}
    assert set(tasks["retro"]) == {"completions", "indices", "prompts"}
    assert set(tasks["forward_eval"]) == {
        "completions",
        "indices",
        "prompts",
        "ground_truth",
    }
    assert set(tasks["nmr_eval"]) == {
        "completions",
        "indices",
        "prompts",
        "ground_truth",
    }
    assert set(tasks["mqc"]) == {
        "completions",
        "indices",
        "ground_truth",
        "prompts",
        "completion_ids",
    }
    assert set(tasks["mol_gen_affinity"]) == {
        "completions",
        "indices",
        "binding_proteins",
        "desired_properties",
        "ground_truth",
    }


def test_design_task_carries_protein_and_properties_per_row():
    prompts = [
        prompt("mol_gen_affinity", protein="P1", desired_properties=DESIRED),
        prompt("mol_gen_affinity", protein="P2", desired_properties=DESIRED),
    ]
    tasks = split_by_task(prompts, ["a", "b"], ["g1", "g2"])

    content = tasks["mol_gen_affinity"]
    assert content["binding_proteins"] == ["P1", "P2"]
    assert content["desired_properties"] == [DESIRED, DESIRED]


def test_indices_allow_scattering_rewards_back_in_order():
    """Simulates what the trainer does with the returned partitions."""
    prompts = [prompt("retro"), prompt("smiles_eval"), prompt("retro")]
    completions = ["r0", "s1", "r2"]
    tasks = split_by_task(prompts, completions, ["g0", "g1", "g2"])

    ordered = [None] * len(completions)
    fake_reward = {"retro": 1.0, "smiles_eval": 0.5}
    for task, content in tasks.items():
        for idx in content["indices"]:
            ordered[idx] = fake_reward[task]

    assert ordered == [1.0, 0.5, 1.0]


def test_completion_ids_default_to_none_per_row():
    prompts = [prompt("mqc"), prompt("mqc")]
    tasks = split_by_task(prompts, ["a", "b"], ["g", "g"])
    assert tasks["mqc"]["completion_ids"] == [None, None]


def test_missing_task_is_rejected():
    with pytest.raises(ValueError, match="valid task"):
        split_by_task([[{"role": "user", "content": "no task key"}]], ["c"], ["g"])


def test_unknown_task_is_rejected():
    """An unrecognised task must fail loudly: it would otherwise be dropped and
    its prompts silently scored zero."""
    with pytest.raises(ValueError, match="Unrecognised task"):
        split_by_task([prompt("not_a_task")], ["c"], ["g"])
