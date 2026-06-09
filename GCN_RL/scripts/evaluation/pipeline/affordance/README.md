# Affordance Data Pipeline

This module computes affordance-based representations for both agent and monkey trajectories.

---

## Overview

The pipeline consists of two separate branches:

- **Agent data**
  - Input: step-level rollout parquet files
  - Output: processed affordance dataframe

- **Monkey data**
  - Input: MATLAB trajectory files (.mat)
  - Output: processed affordance dataframe

Both pipelines produce comparable affordance representations.

---

## Affordance Definition

Affordance is computed based on time-to-contact (TTC):

affordance = value × exp(-λ × TTC)

Where:
- TTC is computed from distance and closing velocity
- λ = 0.4
- values are rescaled to [ε, 1]

---

## Pipeline Structure

### Agent pipeline

1. Load rollout parquet files
2. Convert step-level data → episode trajectories
3. Compute attention / affordance features
4. Convert to long-format prey-level dataframe
5. Scale and bin features

---

### Monkey pipeline

1. Load monkey `.mat` datasets
2. Classify episodes by task
3. Compute affordance per timestep
4. Convert to long-format dataframe
5. Apply shared scaling and binning

---

## Output Files
data/affordance/
agent/
agent_attention_raw.parquet
agent_attention_refined.parquet
agent_attention_processed.parquet

monkey/
monkey_attention_H_raw.parquet
monkey_attention_K_raw.parquet
monkey_attention_processed.parquet

- **raw**: episode-level extracted values  
- **refined**: prey-level long-format  
- **processed**: final dataframe used for analysis  

---

## How to Run
python -m scripts.analysis.affordance.run_affordance 
–config scripts/analysis/affordance/config/affordance.yaml