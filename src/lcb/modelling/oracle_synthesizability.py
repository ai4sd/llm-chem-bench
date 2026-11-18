from functools import partial
from pathlib import Path
from typing import Callable, List, Union

from .dfrscore.model import DFRscore


def create_reward_function(
    model_path: Union[str, Path],
) -> Callable[[List[str], List[str]], List[float]]:
    """
    Create a reward function using the BiMCA as reward model

    Args:
        model_path: Path to model artifacts.

    Returns:
        A callable that ingsests two lists of str (smiles and protein)
        and returns a list of floats.
    """

    model = DFRscore.from_trained_model(model_path)

    def forward_pass(model, smiles: List[str], proteins: List[str] = []) -> List[float]:
        _ = proteins  # Proteins are ignored if provided
        return model.smi_list_to_scores(smiles, batch_size=len(smiles)).tolist()

    return partial(forward_pass, model=model)
