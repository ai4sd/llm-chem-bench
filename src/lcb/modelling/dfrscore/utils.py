"""
Code taken from: https://github.com/Hwoo-Kim/DFRscore/
Based on paper:
    Kim, H., Lee, K., Kim, C., Lim, J., & Kim, W. Y. (2023).
    DFRscore: deep learning-based scoring of synthetic complexity with drug-focused retrosynthetic analysis for high-throughput virtual screening.
    Journal of Chemical Information and Modeling, 64(7), 2432-2444.
"""

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem.rdmolops import GetAdjacencyMatrix
from torch.nn.utils.rnn import pad_sequence as pad
from torch.utils.data import Dataset

HYBRIDIZATION = [
    Chem.rdchem.HybridizationType.UNSPECIFIED,
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
    Chem.rdchem.HybridizationType.OTHER,
]

CHIRALITY = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
    Chem.rdchem.ChiralType.CHI_OTHER,
]


def one_of_k_encoding(x, allowable_set):
    """Encoding."""
    if x not in allowable_set:
        x = allowable_set[-1]
    return list(map(lambda s: x == s, allowable_set))


def get_node_feature(atom):
    """Get node features."""
    return np.array(
        one_of_k_encoding(
            str(atom.GetSymbol()),
            ["C", "N", "O", "F", "S", "Cl", "Br", "I", "B", "P", "ELSE"],
        )
        + one_of_k_encoding(atom.GetTotalDegree(), [0, 1, 2, 3, 4, 5, 6, "ELSE"])
        + one_of_k_encoding(atom.GetFormalCharge(), [-2, -1, 0, 1, 2, "ELSE"])
        + one_of_k_encoding(atom.GetTotalNumHs(), [0, 1, 2, 3, 4, "ELSE"])
        + one_of_k_encoding(atom.GetHybridization(), HYBRIDIZATION)
        + one_of_k_encoding(atom.GetChiralTag(), CHIRALITY)
        + [atom.GetIsAromatic()],
        dtype=bool,
    )


def sssr_to_ring_feature(sssr, num_atoms):
    """Get ring features."""
    ring_feature = np.zeros([num_atoms, 6], dtype=bool)
    for ring in sssr:
        r_size = min(len(ring) - 3, 5)
        for idx in list(ring):
            ring_feature[idx][r_size] = 1
    return ring_feature


class InferenceDataset(Dataset):
    """Mocked dataset for inference."""

    def __init__(self, smi_list: list = None, mol_list: list = None):
        """Set up inference dataset."""
        super().__init__()
        if all([smi_list, mol_list]) or not any([smi_list, mol_list]):
            raise "input for InferenceDataset is wrong."

        if smi_list:
            self.data_list = smi_list
            self.data_type = "SMILES"
        elif mol_list:
            self.data_list = mol_list
            self.data_type = "Mol"

    def __len__(self):
        """Get dataset length."""
        return len(self.data_list)

    def __getitem__(self, idx):
        """Get item from dataset."""
        if self.data_type == "SMILES":
            return self._smi_to_graph_feature(self.data_list[idx])

        elif self.data_type == "Mol":
            return self._mol_to_graph_feature(self.data_list[idx])

    @classmethod
    def _smi_to_graph_feature(cls, smi: str):
        # initialize return value
        data = {"feature": None, "adj": None, "N_atom": None}

        try:
            mol = Chem.MolFromSmiles(smi)
        except Exception:
            return data
        if mol:
            return cls._mol_to_graph_feature(mol)
        else:
            return data

    @staticmethod
    def _mol_to_graph_feature(mol: Chem.rdchem.Mol):
        # initialize return value
        data = {"feature": None, "adj": None, "N_atom": None}

        if not isinstance(mol, Chem.rdchem.Mol):
            return data

        num_atoms = mol.GetNumAtoms()

        # 1. Adjacency
        adj = torch.from_numpy(
            np.asarray(GetAdjacencyMatrix(mol), dtype=bool)
            + np.eye(num_atoms, dtype=bool)
        )

        # 2. Node Feature
        sssr = Chem.GetSymmSSSR(mol)
        node_feature = []
        for atom in mol.GetAtoms():
            node_feature.append(get_node_feature(atom))
        ring_feature = sssr_to_ring_feature(sssr, num_atoms)
        node_feature = np.concatenate(
            [np.stack(node_feature, axis=0), ring_feature], axis=1
        )
        node_feature = torch.from_numpy(node_feature)

        data["feature"] = node_feature
        data["adj"] = adj
        data["N_atom"] = num_atoms

        return data


class DFRscoreCollator:
    """DFRScore Collator."""

    def __init__(self, mode: str):
        """Set up collator."""
        assert mode in ["train", "inference"]
        self.mode = mode

    def __call__(self, batch):
        """Get data from collator."""
        # adjacency: [N,N]
        # node_feature: [N,node]
        sample = dict()
        adj_batch = []
        node_batch = []
        label_batch = []
        none_idx = []

        max_num_atom = np.max(
            np.array([
                b["feature"].size(0) if b["feature"] is not None else 0 for b in batch
            ])
        )

        for data_idx, b in enumerate(batch):
            if b["feature"] is None:
                none_idx.append(data_idx)
                continue

            else:
                num_atoms = b["feature"].size(0)

                adj = torch.zeros((max_num_atom, max_num_atom))
                adj[:num_atoms, :num_atoms] = b["adj"]
                adj_batch.append(adj)

                node_batch.append(b["feature"])
                if self.mode == "train":
                    label_batch.append(b["label"])

        sample["adj"] = torch.stack(adj_batch, 0)
        sample["feature"] = pad(node_batch, batch_first=True, padding_value=0.0)
        sample["none_idx"] = none_idx

        if self.mode == "train":
            sample["label"] = torch.tensor(label_batch)

        return sample


class FeedForward(nn.Module):
    """Feedforward layer"""

    def __init__(self, in_dim, out_dim, hidden_dims, dropout):
        """Set up feedforward layer"""
        super().__init__()
        assert isinstance(hidden_dims, list)
        if len(hidden_dims) == 0:
            self.fcs = nn.ModuleList([nn.Linear(in_dim, out_dim)])
        else:
            self.num_hidden_layers = len(hidden_dims) - 1
            self.fcs = nn.ModuleList([nn.Linear(in_dim, hidden_dims[0])])
            for i in range(self.num_hidden_layers):
                self.fcs.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            self.fcs.append(nn.Linear(hidden_dims[-1], out_dim))
        self.act = nn.ELU()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        """Forward pass through dense layers"""
        for layer in self.fcs[:-1]:
            x = self.act(layer(x))
            x = self.dropout(x)
        x = self.fcs[-1](x)  # prediction layer
        return x


class GraphAttentionLayer(nn.Module):
    """Graph Attention Layer"""

    def __init__(self, emb_dim, num_heads, alpha=0.2, bias=True):
        """Set up graph attention layer"""
        super().__init__()

        assert emb_dim % num_heads == 0, (
            "For GAT layer, emb_dim must be dividable by num_heads."
        )
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.alpha = alpha
        self.bias = bias
        self.leakyrelu = nn.LeakyReLU(negative_slope=alpha)
        self.act = nn.ReLU()
        # self.act = nn.ELU()
        self.W = nn.Linear(
            emb_dim, emb_dim, bias=self.bias
        )  # each W_k = [emb_dim, emb_dim/num_heads]
        self.a = nn.Linear(emb_dim, 2 * num_heads, bias=self.bias)

    def forward(self, x, a):
        """Forward pass through graph attention."""
        wh = self.W(x)  # [B,N,F]
        e = self.get_attention_coeff(wh)  # [B,H,N,N]
        wh = self.transform(wh)  # [B,H,N,F/H]

        inf = torch.tensor(float("-inf")).to(x.device)
        a = a.unsqueeze(1).repeat(1, self.num_heads, 1, 1)
        att_coeff = torch.where(a == 1.0, self.leakyrelu(e), inf)
        attention = torch.softmax(att_coeff, dim=-1)  # [B,H,N,N]
        attention = self.nan_to_num(attention)
        retval = torch.matmul(attention, wh)  # [B,H,N,F/H]
        retval = self.act(self.restore(retval))
        return retval

    def transform(self, tensor):
        """Transform tensor."""
        # input: [B,N,F] -> output: [B,H,N,F/H]
        new_shape = tensor.size()[:-1] + (self.num_heads, -1)
        tensor = tensor.view(new_shape)  # [B,N,H,F/H]
        return tensor.transpose(1, 2)  # [B,H,N,F/H]

    def restore(self, tensor):
        """Restore tensor."""
        # input: [B,H,N,F/H] -> output: [B,N,F]
        tensor = tensor.transpose(1, 2)  # [B,N,H,F/H]
        new_shape = tensor.size()[:-2] + (self.emb_dim,)
        return tensor.reshape(new_shape)  # [B,N,F]

    def nan_to_num(self, attention):
        """Nan to num."""
        attention = torch.where(
            attention.isnan(), torch.Tensor([0.0]).to(attention.data.device), attention
        )
        return attention

    def get_attention_coeff(self, w_h):
        """
        Get attention coefficients.
        """
        # input: [B,N,F], output: [B,H,N,N]
        e12 = self.a(w_h)  # [B,N,F] -> [B,N,2*H]
        e12 = self.transform(e12)  # [B,N,2*H] -> [B,H,N,2]
        e1, e2 = e12[:, :, :, 0].unsqueeze(-1), e12[:, :, :, 1].unsqueeze(-1)
        return e1 + e2.transpose(-2, -1)

    def __repr__(self):
        """
        Get class description.
        """
        return (
            f"{self.__class__.__name__}(\n"
            + f"  activation: {self.act}\n"
            + f"  W: Linear({self.emb_dim} -> {self.emb_dim}, bias={self.bias})\n"
            + f"  a: Linear({self.emb_dim} -> {2 * self.num_heads}, bias={self.bias})\n)"
        )
