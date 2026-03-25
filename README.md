# LRP for Relational Graph Neural Networks (RGCN & RGAT)

This repository provides core functionality for applying Layer-wise Relevance Propagation (LRP) to relational graph neural networks implemented with PyTorch Geometric, specifically:

- RGCNConv (Relational Graph Convolutional Networks)
- RGATConv (Relational Graph Attention Networks)

## Overview

Applying LRP directly to PyTorch Geometric models is not straightforward, because message passing and aggregation (e.g., mean aggregation) are not supported by default in Captum.

This repository implements a practical workaround:

1. LRP is applied to the final linear layer using Captum (LayerLRP).
2. Relevance is then propagated manually through the relational graph layer.

## How it works

The explanation is computed in two steps:

1) Output → Hidden (LRP)
The prediction is decomposed into relevance scores on the hidden node representation using LRP on the final linear layer.

2) Hidden → Graph (manual propagation)

- For RGCN:
  Relevance is redistributed over incoming edges using relation-specific weights. This yields:
  - edge relevance scores
  - node feature relevance scores

- For RGAT:
  Attention weights are used to approximate relevance flow from a node to its neighbors.

## Example

The repository includes a minimal example (`main.py`) that:

- builds a small relational graph
- trains a node classification model
- computes LRP for a selected node
- outputs relevance for:
  - hidden features
  - edges
  - input features

Run with:

python main.py


## Multi-layer RGNNs

The approach extends naturally to multi-layer models:

x → RGNN₁ → RGNN₂ → ... → Linear → y

LRP is applied at the output layer and then propagated backwards layer by layer. Each relational layer requires its own relevance redistribution step.

This allows:
- multi-hop explanations
- attribution across neighborhoods
- tracing relational influence through the network

## Notes

- RGCN implementation assumes no basis or block decomposition.
- RGAT relevance is based on attention and should be interpreted as an approximation.
- This is a practical implementation, not a full theoretical LRP derivation for message passing layers.