from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import RGCNConv, RGATConv
from captum.attr._utils.lrp_rules import EpsilonRule


class RelationalGNN(nn.Module):
    """
    A small relational GNN for node classification.

    Supports:
      - RGCNConv
      - RGATConv

    Forward returns logits for all nodes by default.
    If node_idx is given, returns logits only for that node (shape [1, num_classes]).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_relations: int,
        layer_type: str = "rgcn",   # "rgcn" or "rgat"
        heads: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        layer_type = layer_type.lower()
        if layer_type not in {"rgcn", "rgat"}:
            raise ValueError("layer_type must be 'rgcn' or 'rgat'")

        self.layer_type = layer_type
        self.num_relations = num_relations
        self.dropout = dropout

        if self.layer_type == "rgcn":
            self.conv1 = RGCNConv(
                in_channels=in_channels,
                out_channels=hidden_channels,
                num_relations=num_relations,
            )
        else:
            self.conv1 = RGATConv(
                in_channels=in_channels,
                out_channels=hidden_channels,
                num_relations=num_relations,
                heads=heads,
                concat=False,  # keep output dim = hidden_channels
            )

        self.act = nn.ReLU()
        self.lin = nn.Linear(hidden_channels, out_channels)

        # Captum allows custom rules via module.rule.
        # This is safe and useful for the final linear layer.
        self.lin.rule = EpsilonRule(epsilon=1e-6)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        node_idx: int | None = None,
        return_attention: bool = False,
    ):
        """
        Args:
            x: [num_nodes, in_channels]
            edge_index: [2, num_edges]
            edge_type: [num_edges] long tensor
            node_idx: optional node index for single-node output
            return_attention: for RGAT only

        Returns:
            logits or (logits, hidden, attention)
        """
        attn = None

        if self.layer_type == "rgat" and return_attention:
            hidden, attn = self.conv1(
                x,
                edge_index,
                edge_type=edge_type,
                return_attention_weights=True,
            )
        else:
            hidden = self.conv1(
                x,
                edge_index,
                edge_type=edge_type,
            )

        hidden = self.act(hidden)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        logits = self.lin(hidden)

        if node_idx is not None:
            logits = logits[node_idx].unsqueeze(0)

        if return_attention:
            return logits, hidden, attn
        return logits