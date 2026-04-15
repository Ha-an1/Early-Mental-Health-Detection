# 🧮 Algorithm Details: Temporal Mental Health Risk Assessment (TARP)

This document provides a highly detailed mathematical and algorithmic breakdown of the mental health risk prediction pipeline. The system combines sequence modelling via Long Short-Term Memory (LSTM) networks with a custom Temporal Risk Accumulation (TRA) layer to model psychological states over time.

---

## 1. High-Level Architecture Overview

The pipeline processes input diary entries as temporal sequences rather than isolated texts. 

The architecture flow is:
1. **Raw Text Sequence**: $[T_1, T_2, ..., T_{25}]$
2. **Embedder (all-MiniLM-L6-v2)**: Converts strings to 384-dimensional dense vectors $[E_1, E_2, ..., E_{25}]$.
3. **LSTM Layer**: Maps semantic text features into hidden states representing short-term context.
4. **TRA Layer**: Specifically accumulates temporal "risk" across the timeline to compute a dynamic mental health state trajectory.
5. **Classifier**: Combines sequence history to predict the trajectory endpoint (Low to High Risk).

---

## 2. Mathematical Definition of Layers

### A. NLP Embedding Layer
We embed daily diary entries utilizing Sentences Transformers via the pre-trained `all-MiniLM-L6-v2` model. This creates a dense, semantically meaningful feature representation of text without needing task-specific fine-tuning.

* For each daily entry $T_t$:
    * $E_t = \text{MiniLM}(T_t)$ where $E_t \in \mathbb{R}^{384}$

### B. Long Short-Term Memory (LSTM) Encoders
To model daily transitions (e.g. going from anxious to depressive themes), we utilize a 2-layer LSTM with 128 hidden units and 30% dropout between layers.

* The recurrence relation at time $t$:
    * $H_t, C_t = \text{LSTM}(E_t, H_{t-1}, C_{t-1})$
* $H_t \in \mathbb{R}^{128}$ captures the high-level semantic sentiment representation up to day $t$.

### C. The Core Innovation: Temporal Risk Accumulation (TRA) Layer
Unlike a standard LSTM where tracking long-term states like "accumulated distress" requires implicitly learning patterns deep inside hidden states, the TRA layer explicitly defines a psychological accumulation process.

The layer defines a secondary hidden vector known as the **Risk Vector**, $R_t \in \mathbb{R}^{32}$.

1. **Update Vector Generation ($U_t$)**:
   The current day's LSTM hidden state $H_t$ is projected into the risk sub-space via a learned dense layer and a $\text{tanh}$ activation to model new short-term pressures:
   $$ U_t = \text{tanh}(W_{r} \cdot H_t + b_{r}) $$
   *(where $W_{r} \in \mathbb{R}^{32 \times 128}$)*

2. **Learnable Temporal Dynamics ($\alpha, \beta$)**:
   The model learns two global scalar parameters representing human psychological dynamics:
   * **$\alpha$ (Retention Rate)**: The persistence of yesterday's mental state. To bias the model toward realistic retention values, raw $\alpha$ is initialised around 2.2, passed through a sigmoid to yield $\approx 0.9$ (meaning 90% of yesterday's underlying risk naturally carries over).
   * **$\beta$ (Update Strength)**: How strongly novel daily input perturbs the current state. Raw $\beta$ is initialised around -0.8, passed through a sigmoid to yield $\approx 0.31$.

   Therefore, the full risk state updates via:
   $$ R_t = \sigma(\alpha_{raw}) \cdot R_{t-1} + \sigma(\beta_{raw}) \cdot U_t $$

3. **Risk Trajectory Score Formulation**:
   At each timestep $t$, the continuous risk state variable $R_t$ can be squashed to a single [0,1] scalar to map out a clear human-readable trajectory.
   $$ \text{RiskScore}_t = \sigma(W_{score} \cdot R_t + b_{score}) $$ 

### D. The Classifier Layer
The final prediction logic classifies the overall state at the end of the 25-day epoch. To leverage both explicit psychological accumulation and semantic context:
1. We concatenate the terminal LSTM hidden state and final TRA risk vector:
   $$ F = [H_{25} \parallel R_{25}] \in \mathbb{R}^{128 + 32 = 160} $$
2. We pass the joint vector sequence $F$ into a 2-layer MLP (units: 64 $\to$ 4) accompanied by Layer Normalization and GELU activation.
3. A Softmax operation produces confidence logits for the four discrete target severity categories (0: Low Risk, 1: Mild, 2: Moderate, 3: High).

---

## 3. Loss Functions & Optimisation
The model undergoes joint supervision utilizing a multi-objective hybrid loss function, penalizing discrete classification mistakes, regression trajectory inaccuracies, and scientifically implausible risk swings. 

The global loss $L_{global}$ combines three components:

$$ L_{global} = L_{CE} + \lambda_{reg} L_{MSE} + \lambda_{smooth} L_{smooth} $$

### Component 1: Inverse-Frequency Class Weighted Cross Entropy ($L_{CE}$)
Due to the possibility of imbalanced samples (e.g. fewer "High Risk" cases), Cross Entropy checks classification correctness weighted inversely against class presentation size:
$$ w_c = \frac{N_{total}}{4 \cdot N_c} $$
$$ L_{CE} = -\sum_{c=1}^{4} w_{c} \cdot y_{true, c} \cdot \log(\hat{y}_{pred, c}) $$

### Component 2: Trajectory Supervision ($L_{MSE}$)
We want our TRA Risk Score outputs to directly correlate closely with ground-truth psychometric evaluations [0-100]. Predictions [0,1] predict against ground-truths normalised down by division by 100.
$$ L_{MSE} = \frac{1}{T} \sum_{t=1}^{T} (\text{RiskScore}_t - \frac{S_{true, t}}{100})^2 $$
*Weight ($\lambda_{reg}$): Very high impact (50.0) forces the TRA to correctly reflect numerical mood levels.*

### Component 3: Temporal Smoothness Regularisation ($L_{smooth}$)
Most mental states decay or grow smoothly. Erratic jumping between completely different states day-over-day is artificially prevented using a first-order difference penalty.
$$ L_{smooth} = \frac{1}{T-1} \sum_{t=1}^{T-1} (\text{RiskScore}_{t+1} - \text{RiskScore}_{t})^2 $$
*Weight ($\lambda_{smooth}$): Low impact (0.005) ensures regularisation doesn't flatline legitimate high-variance crisis moments.*

---

## 4. Engineering Optimisations
* **Embedding Memory Caching:** Because computing Sentence-Transformer embeddings via `all-MiniLM-L6-v2` is $O(N)$ with large overheads on textual corpuses, caching logic uses an `MD5 Hash` of the raw sequence dataset strings. Subsequent runs match the hash and load flattened numpy arrays directly from a `.npy` disk, shaving minutes off of training setups.
* **Cosine Annealing Learning Rate:** Starting optimiser steps at `2e-3` aggressively climbs out of local minima, gradually decaying in a cosine curve down to a minimum rate of `1e-5`, preventing overshoot on parameter convergence during late-stage training periods. Gradient clipping (`max_norm = 1.0`) helps safeguard LSTM recurrent unrolling from exploring exploding gradients.
