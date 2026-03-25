from __future__ import annotations

import torch
from captum.attr import LayerLRP
from torch_geometric.nn import RGCNConv


class LinearWrapper(torch.nn.Module):
    """
    Wrap only the final linear layer so that LRP does not
    traverse PyG message passing (which breaks due to MeanAggregation).
    """
    def __init__(self, linear_layer):
        super().__init__()
        self.lin = linear_layer

    def forward(self, h):
        return self.lin(h)


def compute_hidden_relevance(
    model,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    node_idx: int,
    target_class: int,
) -> torch.Tensor:
    """
    Compute LRP ONLY through the final linear layer.

    This avoids Captum trying to propagate through
    PyG MessagePassing (MeanAggregation), which has no rule.

    Returns:
        hidden relevance tensor aligned with hidden node representations.
    """
    model.eval()

    # ---- forward manually up to hidden layer ----
    with torch.no_grad():
        hidden = model.conv1(x, edge_index, edge_type=edge_type)
        hidden = model.act(hidden)

    # ---- isolate node ----
    h_node = hidden[node_idx].unsqueeze(0)  # [1, F]
    h_node.requires_grad_(True)

    # ---- wrap linear layer only ----
    wrapper = LinearWrapper(model.lin)
    wrapper.eval()

    layer_lrp = LayerLRP(wrapper, wrapper.lin)

    hidden_rel_node = layer_lrp.attribute(
        inputs=h_node,
        target=target_class,
        attribute_to_layer_input=True,
    )

    # ---- expand back to graph ----
    hidden_rel = torch.zeros_like(hidden)
    hidden_rel[node_idx] = hidden_rel_node.squeeze(0)

    return hidden_rel


@torch.no_grad()
def redistribute_rgcn_relevance_to_edges_and_inputs(
    conv: RGCNConv,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    hidden_relevance: torch.Tensor,
    eps: float = 1e-6,
):
    """
    Approximate epsilon-LRP style redistribution through a plain RGCN layer.

    Assumptions:
      - plain RGCNConv without basis or block decomposition
      - x shape [N, Fin]
      - hidden_relevance shape [N, Fout]

    Returns:
      edge_relevance: [E]
      node_input_relevance: [N, Fin]
    """
    if getattr(conv, "num_bases", None) is not None:
        if conv.num_bases is not None:
            raise NotImplementedError("This helper does not support num_bases.")

    if getattr(conv, "num_blocks", None) is not None:
        if conv.num_blocks is not None:
            raise NotImplementedError("This helper does not support num_blocks.")

    weight = conv.weight
    if weight is None:
        raise RuntimeError("Could not access conv.weight on this RGCNConv instance.")

    src, dst = edge_index
    num_edges = edge_index.size(1)

    node_input_relevance = torch.zeros_like(x)
    edge_relevance = torch.zeros(num_edges, dtype=x.dtype, device=x.device)

    for e in range(num_edges):
        s = int(src[e].item())
        d = int(dst[e].item())
        r = int(edge_type[e].item())

        x_s = x[s]             # [Fin]
        W_r = weight[r]        # [Fin, Fout]

        # Message before aggregation:
        z = x_s @ W_r          # [Fout]

        denom = z + eps * torch.sign(z)
        denom = torch.where(denom == 0, torch.full_like(denom, eps), denom)

        rel_out = hidden_relevance[d]      # [Fout]
        rel_msg = (z / denom) * rel_out    # [Fout]

        # Redistribute message relevance back to source features
        feat_contrib = torch.abs(x_s.unsqueeze(1) * W_r)   # [Fin, Fout]
        feat_norm = feat_contrib.sum(dim=0, keepdim=True) + eps
        feat_rel = (feat_contrib / feat_norm) * rel_msg.unsqueeze(0)
        feat_rel = feat_rel.sum(dim=1)  # [Fin]

        node_input_relevance[s] += feat_rel
        edge_relevance[e] = rel_msg.sum()

    return edge_relevance, node_input_relevance


@torch.no_grad()
def compute_rgat_edge_relevance_from_attention(
    hidden_relevance: torch.Tensor,
    attention_tuple,
) -> torch.Tensor:
    """
    Practical relevance heuristic for RGAT:
    combine edge attention with destination-node hidden relevance.

    attention_tuple is expected to be:
        (edge_index, alpha)
    """
    if attention_tuple is None:
        raise ValueError("attention_tuple is None")

    edge_index_attn, alpha = attention_tuple
    _, dst = edge_index_attn

    if alpha.dim() == 2:
        alpha_score = alpha.mean(dim=-1)
    else:
        alpha_score = alpha

    dst_rel = hidden_relevance[dst].sum(dim=-1)
    edge_relevance = alpha_score * dst_rel
    return edge_relevance