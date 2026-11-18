import json
from functools import partial
from pathlib import Path
from typing import Callable, List, Union

import numpy as np
import pytorch_lightning as pl
import torch
from paccmann_predictor.models.bimodal_mca import BimodalMCA
from pytoda.proteins.protein_language import ProteinLanguage
from pytoda.proteins.transforms import SequenceToTokenIndexes
from pytoda.smiles.smiles_language import SMILESTokenizer
from pytoda.transforms import Compose, LeftPadding, ToTensor
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error
from torch import Tensor


class AffinityModel(pl.LightningModule):
    """Protein ligand binding affinity prediction model."""

    def __init__(self, params: dict) -> None:
        """
        Set up model

        Args:
            params: Dictionary with hyperparameter to set up model.
        """
        super().__init__()
        self.save_hyperparameters()
        self.model = BimodalMCA(params)

        self.num_params = sum(p.numel() for p in self.model.parameters())

    def forward(self, smiles: torch.Tensor, proteins: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the Bimodal MCA.

        Args:
            smiles: 2D Tensor of token indexes
            proteins: 2D Tensor of token indexes

        Returns:
            1D Tensor with one float per sample.
        """
        return self.model.forward(smiles, proteins)[0]

    def inference(self, smiles: Tensor, proteins: Tensor) -> Tensor:
        """
        Inference endpoint.

        Args:
            smiles: 2D Tensor of token indexes
            proteins: 2D Tensor of token indexes

        Returns:
            1D Tensor with one float per sample.
        """
        with (
            torch.no_grad(),
            torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=self.device.type == "cuda",
            ),
        ):
            yhat = self(smiles, proteins)

        return yhat.detach().cpu().squeeze().float()

    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        """
        Performs a training step

        Args:
            batch: Tuple of tensors for model input
            batch_idx: index of current batch

        Returns:
            Loss
        """
        _ = batch_idx
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            smiles, proteins, y = batch
            y_hat = self(smiles, proteins)
            loss = self.model.loss(y_hat, y)
        return loss.float()

    def validation_step(self, batch: tuple, batch_idx: int) -> None:
        """
        Performs a validation step

        Args:
            batch: Tuple of tensors for model input
            batch_idx: index of current batch

        Returns:
            Loss
        """
        _ = batch_idx
        smiles, proteins, y = batch

        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            y_hat = self(smiles, proteins)
            loss = self.model.loss(y_hat, y)
        y = y.cpu().detach().squeeze().tolist()
        y_hat = y_hat.cpu().detach().squeeze().tolist()
        rmse = np.sqrt(mean_squared_error(y_hat, y))
        pearson = pearsonr(y_hat, y)[0]
        spearman = spearmanr(y_hat, y)[0]
        self.log("val_loss", loss)
        self.log("val_rmse", rmse)
        self.log("val_pearson", pearson)
        self.log("val_spearman", spearman)

    def test_step(self, batch: tuple, batch_idx: int) -> None:
        """
        Performs a testing step

        Args:
            batch: Tuple of tensors for model input
            batch_idx: index of current batch

        Returns:
            Loss
        """
        _ = batch_idx
        smiles, proteins, y = batch
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            y_hat = self(smiles, proteins)
            loss = self.model.loss(y_hat, y)

        y = y.cpu().detach().squeeze().tolist()
        y_hat = y_hat.cpu().detach().squeeze().tolist()
        rmse = np.sqrt(mean_squared_error(y_hat, y))
        pearson = pearsonr(y_hat, y)[0]
        spearman = spearmanr(y_hat, y)[0]
        self.log("test_loss", loss)
        self.log("test_rmse", rmse)
        self.log("test_pearson", pearson)
        self.log("test_spearman", spearman)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """
        Configures the model optimizer

        Returns:
            ADAM optimizer
        """
        return torch.optim.Adam(
            self.model.parameters(), lr=self.hparams["params"]["lr"]
        )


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
    model_path = Path(model_path)
    with (model_path / "model_params.json").open() as fp:
        params = json.load(fp)

    # Set up model and load weights
    affinity_predictor = AffinityModel.load_from_checkpoint(
        model_path / "last.ckpt", weights_only=False
    )
    affinity_predictor = affinity_predictor.float()
    affinity_predictor.eval()

    max_smiles_length = params.get("ligand_padding_length", None)
    max_protein_length = params.get("receptor_padding_length", None)

    smiles_tokenizer = SMILESTokenizer(
        vocab_file=Path(model_path) / "smiles_language",
        augment=False,
        canonical=params.get(
            "test_smiles_canonical", params.get("augment_smiles", False)
        ),
        kekulize=params.get("smiles_kekulize", False),
        all_bonds_explicit=params.get("smiles_bonds_explicit", False),
        all_hs_explicit=params.get("smiles_all_hs_explicit", False),
        remove_bonddir=params.get("smiles_remove_bonddir", False),
        remove_chirality=params.get("smiles_remove_chirality", False),
        selfies=params.get("selfies", False),
        sanitize=params.get("sanitize", False),
        padding=params.get("ligand_padding", True),
        padding_length=max_smiles_length,
    )
    smiles_tokenizer.set_smiles_transforms(augment=False)

    protein_tokenizer = ProteinLanguage(
        amino_acid_dict="iupac", add_start_and_stop=False
    )

    protein_transforms = Compose([
        SequenceToTokenIndexes(protein_language=protein_tokenizer),
        LeftPadding(
            padding_length=max_protein_length,
            padding_index=protein_tokenizer.token_to_index["<PAD>"],
        ),
        ToTensor(),
    ])

    def forward_pass(
        smiles: List[str],
        proteins: List[str],
        model: AffinityModel,
        smiles_tokenizer: SMILESTokenizer,
        protein_transforms: Compose,
    ) -> List[float]:
        if len(smiles) != len(proteins):
            raise ValueError(
                f"Needs same-lengths lists, not {len(smiles)} and {len(proteins)}"
            )
        if any(len(x) > max_smiles_length for x in smiles):
            raise ValueError(f"Max SMILES length is {max_smiles_length}")
        if any(len(x) > max_protein_length for x in proteins):
            raise ValueError(f"Max Protein length is {max_protein_length}")

        # Tokenize and prepare batch
        smiles_tensor = torch.stack([
            smiles_tokenizer.smiles_to_token_indexes(smi) for smi in smiles
        ]).to(model.device)
        protein_tensor = torch.stack([
            protein_transforms(protein) for protein in proteins
        ]).to(model.device)
        result = model.inference(smiles=smiles_tensor, proteins=protein_tensor)
        return result.float().tolist()

    return partial(
        forward_pass,
        model=affinity_predictor,
        smiles_tokenizer=smiles_tokenizer,
        protein_transforms=protein_transforms,
    )
