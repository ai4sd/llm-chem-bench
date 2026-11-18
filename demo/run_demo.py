"""A small, self-contained demo of GraniteChem's data, evaluation and reward code.

    python demo/run_demo.py

Runs on CPU in a few seconds, downloads nothing and needs no model weights: the
point is that a reviewer can check out the repository, install it, and see the
pieces work before committing a GPU to a real run.

Four steps, each using the same code a real run uses:

1. **Build a dataset.** Six records are written with the helpers every script in
   `data/` uses, so the chat-record format of the released files is visible in
   miniature - a forward-reaction benchmark and a multiple-choice one.
2. **Route it.** The harness detects which benchmark each parquet belongs to from
   its name and columns, as `scripts/eval.py list-benchmarks` does.
3. **Score answers.** Stand-in "model" answers - deliberately a mix of correct,
   wrong and malformed - are written in the format `scripts/eval.py infer` would
   produce, then scored by the real evaluation command. The printed metrics are
   the same ones the paper's tables are made of.
4. **Reward the same answers.** The GRPO reward used in stage 3 is applied to
   those answers, which shows what the training signal looks like per completion.

What this demo cannot show is generation itself: that needs the 8B checkpoint and
a GPU (see the Evaluation section of README.md). Everything here is the scoring
and data machinery around it.
"""

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # the top-level `data` package
sys.path.insert(0, str(REPO / "src"))

from data.utils import chat_record, write_parquet  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
DATA_DIR = OUT / "data"

# ---------------------------------------------------------------------------
# A simulated benchmark: three reactions and three questions.
# ---------------------------------------------------------------------------
# (reactants, true product, what our stand-in model answered)
REACTIONS = [
    ("CC(=O)O.CCO", "CCOC(C)=O", "CCOC(C)=O"),  # right
    ("c1ccc(C=O)cc1.[BH4-].[Na+]", "OCc1ccccc1", "OCc1ccccc1"),  # right
    ("CC(=O)Cl.CNC", "CC(=O)N(C)C", "CC(=O)OC"),  # wrong but valid
]
QUESTIONS = [
    ("Which element has the highest electronegativity?", "A", "A"),  # right
    ("How many protons does carbon have?", "C", "C"),  # right
    ("Which is an alkali metal?", "B", "Not sure."),  # abstains: no letter
]
OPTIONS = {
    0: ["Fluorine", "Oxygen", "Nitrogen", "Chlorine"],
    1: ["4", "8", "6", "12"],
    2: ["Calcium", "Sodium", "Aluminium", "Iron"],
}


def step_1_build_dataset() -> dict:
    """Write the two benchmark parquets with the shared record helpers."""
    forward = [
        chat_record(
            f"Predict the product of this reaction: {reactants}",
            product,
            eval_func="smiles_eval",
            target=product,
        )
        for reactants, product, _ in REACTIONS
    ]
    choice = [
        chat_record(
            "\n".join([
                question,
                *(f"{letter}. {text}" for letter, text in zip("ABCD", OPTIONS[i])),
            ]),
            answer,
            eval_func="mqc",
            target=answer,
        )
        for i, (question, answer, _) in enumerate(QUESTIONS)
    ]
    paths = {
        "rxn_fwd": write_parquet(DATA_DIR / "rxn_fwd_demo.parquet", forward),
        "mmlu_chem": write_parquet(DATA_DIR / "mmlu_chem_demo.parquet", choice),
    }
    print(f"[1] wrote {len(forward)} reaction and {len(choice)} question records")
    print(f"    one record looks like: {json.dumps(forward[0])[:96]}...")
    return paths


def step_2_route(paths: dict) -> None:
    """Show which benchmark the harness assigns each file to."""
    from lcb.evaluation.data import discover_parquets

    found = discover_parquets(DATA_DIR)
    for name, path in found.items():
        print(f"[2] {path.name} -> benchmark '{name}'")
    missing = set(paths) - set(found)
    assert not missing, f"these files did not route to a benchmark: {missing}"


def step_3_score() -> dict:
    """Write stand-in answers, then score them with the real evaluation command."""
    inferences = {
        "rxn_fwd": [
            {
                "messages": None,
                "target": product,
                "inference": answered,
                "inferences": [answered],
            }
            for _, product, answered in REACTIONS
        ],
        "mmlu_chem": [
            {
                "messages": None,
                "target": answer,
                "inference": answered,
                "inferences": [answered],
            }
            for _, answer, answered in QUESTIONS
        ],
    }
    for name, records in inferences.items():
        path = OUT / f"inference_{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        print(f"[3] wrote {len(records)} stand-in answers -> {path.name}")

    command = [
        sys.executable,
        "scripts/eval.py",
        "evaluate",
        # The three subcommands share one option set, so --model is required even
        # though scoring never loads a model; it is recorded as provenance.
        "--model",
        "demo-no-model",
        "--output-dir",
        str(OUT),
        "--no-text",
        "--only",
        "rxn_fwd,mmlu_chem",
        "--pass-at-ks",
        "1",
    ]
    print(f"[3] running: {' '.join(command[1:])}")
    result = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-2000:])
        print(result.stderr[-2000:], file=sys.stderr)
        raise SystemExit("the evaluation command failed")

    results = json.loads((OUT / "results.json").read_text())
    forward, choice = results["rxn_fwd"], results["mmlu_chem"]
    print(
        f"[3] rxn_fwd    : pass@1 {forward['pass@1']:.2f}  "
        f"validity {forward['validity']:.2f}  n={forward['n_samples']}"
    )
    print(
        f"[3] mmlu_chem  : accuracy {choice['accuracy']:.2f}  "
        f"no-answer rate {choice['no_answer_rate']:.2f}  n={choice['n_samples']}"
    )
    print("[3]              (the third answer names no A-J letter, so it counts as")
    print("[3]               an abstention rather than a wrong answer)")
    return results


def step_4_reward() -> list:
    """Apply the stage-3 GRPO reward to the same answers."""
    from lcb.modelling.reward_tasks import smiles_reward_func

    targets = [product for _, product, _ in REACTIONS]
    answers = [answered for _, _, answered in REACTIONS]
    rewards = smiles_reward_func(targets, answers)
    for (_, product, answered), reward in zip(REACTIONS, rewards):
        verdict = "exact" if answered == product else "partial credit"
        print(f"[4] reward {reward:.3f}  ({verdict})  predicted {answered}")
    return rewards


def main():
    """Run the four steps and report where the outputs went."""
    OUT.mkdir(parents=True, exist_ok=True)
    # A stale results.json would be merged into rather than replaced, since a
    # filtered `evaluate` is meant to refresh one benchmark of a full run.
    for stale in OUT.glob("*.json*"):
        stale.unlink()

    paths = step_1_build_dataset()
    step_2_route(paths)
    results = step_3_score()
    rewards = step_4_reward()

    # The numbers the two correct-plus-one-wrong answer sets have to give.
    assert results["rxn_fwd"]["pass@1"] == 2 / 3
    assert results["rxn_fwd"]["validity"] == 1.0
    assert results["mmlu_chem"]["accuracy"] == 2 / 3
    assert results["mmlu_chem"]["no_answer_rate"] == 1 / 3
    assert rewards[0] == 1.0 and rewards[1] == 1.0 and 0.0 < rewards[2] < 1.0

    print(f"\n[ok] every expected value matched. Outputs are in {OUT}")
    print("     results.json           the metrics above")
    print("     eval_*.jsonl           per-row scoring, for inspection")
    print("     data/*.parquet         the simulated benchmark")


if __name__ == "__main__":
    main()
