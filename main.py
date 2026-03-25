from __future__ import annotations

import torch
import torch.nn.functional as F
import numpy as np

from models import RelationalGNN
from lrp_utils import (
    compute_hidden_relevance,
    redistribute_rgcn_relevance_to_edges_and_inputs,
    compute_rgat_edge_relevance_from_attention,
)


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def build_toy_graph():
    """
    Small relational graph for node classification.
    """
    num_nodes = 8
    in_channels = 6
    num_relations = 4
    num_classes = 3

    x = torch.randn(num_nodes, in_channels, dtype=torch.float32)

    edge_index = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 0, 2, 4, 6, 7],
            [1, 2, 3, 4, 5, 6, 7, 2, 4, 6, 0, 1],
        ],
        dtype=torch.long,
    )

    edge_type = torch.tensor(
        [0, 1, 2, 3, 0, 1, 2, 1, 2, 3, 0, 1],
        dtype=torch.long,
    )

    y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], dtype=torch.long)

    train_mask = torch.tensor([1, 1, 1, 1, 1, 0, 0, 0], dtype=torch.bool)
    test_mask = ~train_mask

    return {
        "x": x,
        "edge_index": edge_index,
        "edge_type": edge_type,
        "y": y,
        "train_mask": train_mask,
        "test_mask": test_mask,
        "num_nodes": num_nodes,
        "in_channels": in_channels,
        "num_relations": num_relations,
        "num_classes": num_classes,
    }


def train_model(
    model: RelationalGNN,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    epochs: int = 200,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()

        logits = model(x, edge_index, edge_type)  # [N, C]
        loss = F.cross_entropy(logits[train_mask], y[train_mask])

        loss.backward()
        optimizer.step()

        if epoch % 25 == 0 or epoch == 1:
            pred = logits.argmax(dim=-1)
            train_acc = (pred[train_mask] == y[train_mask]).float().mean().item()
            print(f"epoch={epoch:03d}  loss={loss.item():.4f}  train_acc={train_acc:.3f}")


@torch.no_grad()
def evaluate_model(
    model: RelationalGNN,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    y: torch.Tensor,
    test_mask: torch.Tensor,
) -> None:
    model.eval()
    logits = model(x, edge_index, edge_type)
    pred = logits.argmax(dim=-1)
    test_acc = (pred[test_mask] == y[test_mask]).float().mean().item()
    print(f"test_acc={test_acc:.3f}")


def explain_node_with_lrp(
    model: RelationalGNN,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    node_idx: int,
) -> None:
    """
    1) predict for one node
    2) compute LayerLRP on classifier input
    3) redistribute relevance
    """
    model.eval()

    if model.layer_type == "rgat":
        logits, hidden, attention = model(
            x,
            edge_index,
            edge_type,
            node_idx=node_idx,
            return_attention=True,
        )
    else:
        logits = model(
            x,
            edge_index,
            edge_type,
            node_idx=node_idx,
            return_attention=False,
        )
        hidden = None
        attention = None

    pred_class = int(logits.argmax(dim=-1).item())
    pred_score = float(logits[0, pred_class].item())

    print("\n=== explanation target ===")
    print(f"node_idx      : {node_idx}")
    print(f"pred_class    : {pred_class}")
    print(f"pred_logit    : {pred_score:.6f}")

    hidden_rel = compute_hidden_relevance(
        model=model,
        x=x,
        edge_index=edge_index,
        edge_type=edge_type,
        node_idx=node_idx,
        target_class=pred_class,
    )

    print("\n=== hidden relevance ===")
    print("shape:", tuple(hidden_rel.shape))
    print(hidden_rel)

    if model.layer_type == "rgcn":
        edge_rel, input_rel = redistribute_rgcn_relevance_to_edges_and_inputs(
            conv=model.conv1,
            x=x,
            edge_index=edge_index,
            edge_type=edge_type,
            hidden_relevance=hidden_rel,
        )

        print("\n=== rgcn edge relevance ===")
        print(edge_rel)

        print("\n=== rgcn input feature relevance per node ===")
        print(input_rel)

    elif model.layer_type == "rgat":
        edge_rel = compute_rgat_edge_relevance_from_attention(
            hidden_relevance=hidden_rel,
            attention_tuple=attention,
        )

        print("\n=== rgat attention-based edge relevance ===")
        print(edge_rel)


def main():
    set_seed(7)
    data = build_toy_graph()

    x = data["x"]
    edge_index = data["edge_index"]
    edge_type = data["edge_type"]
    y = data["y"]
    train_mask = data["train_mask"]
    test_mask = data["test_mask"]

    # Choose one:
    layer_type = "rgcn"
    # layer_type = "rgat"

    model = RelationalGNN(
        in_channels=data["in_channels"],
        hidden_channels=12,
        out_channels=data["num_classes"],
        num_relations=data["num_relations"],
        layer_type=layer_type,
        heads=2,
        dropout=0.1,
    )

    print(f"Using layer type: {layer_type}")
    train_model(
        model=model,
        x=x,
        edge_index=edge_index,
        edge_type=edge_type,
        y=y,
        train_mask=train_mask,
        epochs=150,
        lr=1e-2,
    )
    evaluate_model(
        model=model,
        x=x,
        edge_index=edge_index,
        edge_type=edge_type,
        y=y,
        test_mask=test_mask,
    )

    # Explain one node
    explain_node_with_lrp(
        model=model,
        x=x,
        edge_index=edge_index,
        edge_type=edge_type,
        node_idx=2,
    )


if __name__ == "__main__":
    main()