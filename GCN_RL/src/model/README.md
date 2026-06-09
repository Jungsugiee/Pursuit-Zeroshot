# Model: GATRNN Actor-Critic

This module implements a graph-based recurrent actor-critic model for multi-target decision-making tasks.

---

## Overview

The model combines:

- Affordance calculation
- Graph-based encoding (GCN)
- Recurrent temporal processing (RNN)
- Actor-Critic architecture

---

## Architecture

## ![Model Architecture](../../results/figures/figure1/architecture.png)

## Key Components

### `policy.py`

- Main model: `GATRNNActorCritic`
- Handles full forward pass
- Outputs action distribution and value

### `modules.py`

- Graph encoder (e.g., `CustomWeightGCN`)
- Recurrent module (`BatchedRNNModel`)
- Supporting components

---

## Input

```text
[batch, seq_len, num_nodes, num_features]
```

## Output

```text
[batch, seq_len, num_nodes, num_features]
```
