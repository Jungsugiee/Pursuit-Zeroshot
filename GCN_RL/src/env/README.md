# Gym-Forager Environment

A custom reinforcement learning environment for studying foraging behavior with targets.

---

## Overview

Gym-Forager simulates an agent interacting with multiple prey in a 2D space.  
Each prey has a position and value, and the agent learns to select and capture targets efficiently.

## ![play exmaple](../../data/examples/example.gif)

---

## Features

- Multiple prey with different values
- Configurable observation types
- Compatible with graph-based models (GCN, attention)
- JAX-based batched simulation

---

## Environment

**Observation**

- Agent position
- Prey positions, values, indices

**Action**

- Continuous 2D movement

**Reward**

- Based on prey value

**Termination**

- Capture or max steps reached

---

## Example

```python
from src.env.env import GymForager
from src.env.wrappers import ClipAction2Dim

env = GymForager(prey_num=2, obs_type_key="default", friction=0.1)
env = ClipAction2Dim(env)

obs, state = env.reset(key, env.default_params)
```

## Configuration

    •	prey_num: number of prey
    •	obs_type_key: observation type
    •	friction: movement friction
    •	task_type: task variant
