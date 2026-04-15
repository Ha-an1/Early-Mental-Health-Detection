# AI-Based Early Mental Health Risk Detection from Text

## 1. Problem Statement
Mental health deterioration (e.g., depression) is rarely an instantaneous event; it is a **temporal process** that unfolds over days, weeks, or months through subtle emotional and behavioral changes.  
Existing assessments often rely on **static markers** (single-point questionnaires), which fail to:
- Capture the **accumulation** of stress and risk over time.
- Contextualize a single day's mood within the broader **emotional history** of the individual.
- Provide early warning signals based on **escalating trajectories** before a crisis occurs.

## 2. Our Solution: Sequential Modeling
This system addresses this by treating mental health as a longitudinal sequence. We implemented a deep learning pipeline that analyzes daily diary entries to predict current risk while explicitly modeling the "emotional carry-over" from previous days.

## 3. The Algorithm: LSTM + TRA Mechanism
Our core innovation is the integration of **Long Short-Term Memory (LSTM)** networks with a custom **Temporal Risk Accumulation (TRA)** layer.

### LSTM Layer
Captures high-level semantic patterns and emotional nuances from the diary text. It handles the "short-term" context of a single day’s entry within the current week.

### Custom TRA Layer
Explicitly models the "emotional memory" of the user.  
It uses two learnable parameters to maintain a running risk state ($R_t$):
- **$\alpha$ (Retention)**: Controls how much risk from yesterday is carried over to today.
- **$\beta$ (Update)**: Controls how much weight today's new stressors have in updating the overall risk score.

**The Formula:**  
$R_t = \sigma(\alpha \cdot R_{t-1} + \beta \cdot \text{tanh}(W_{update} \cdot H_t))$

This enables the model to distinguish between a "bad day" in an otherwise stable period versus a "bad day" that is part of a dangerous escalating trend.

## 4. Implementation Details
### Dataset
- **Source**: Synthetic longitudinal dataset of 25-day daily diaries for 24 users.
- **Structure**: Includes `raw_text`, continuous `depression_score` (0-100), and categorical `mental_health_state` (0-3).
- **Processing**: Sequences are grouped by user and sorted chronologically to ensure the model learns temporal order.

### Model Training
- **Embeddings**: Uses `all-MiniLM-L6-v2` (Sentence-Transformers) to convert diary text into 384-dimensional semantic vectors.
- **Supervision**: A hybrid loss function combining:
  1. **Cross-Entropy**: For final risk state classification (Low to High).
  2. **MSE (Mean Squared Error)**: For supervising the individual daily risk scores (Regression).
  3. **Temporal Smoothness ($L_{smooth}$)**: A custom regularization term that penalizes abrupt, unrealistic jumps in risk scores, ensuring the model prefers smooth, realistic trajectories.

## 5. Unique Features
1. **Accumulated Risk Modeling**: Unlike vanilla LSTMs, our TRA layer explicitly quantifies "accumulated distress," making the risk score more interpretable.
2. **Explainable AI (XAI)**: The system visualizes the "Model Decision Insight," showing exactly how much of today's risk score is attributed to **Past History** vs. **New Input**.
3. **Recovery Detection**: The model distinguishes between recovery phases (decreasing risk) and deterioration, providing different guidance for each.
4. **Automated Reporting**: Generates a professional Post-Simulation PDF report summarizing the "Series of Events" and providing clinical context.

## 6. Technology Stack
- **Deep Learning**: `PyTorch` (LSTM, Custom Layers, Regularization)
- **NLP**: `Sentence-Transformers` (MiniLM) for high-performance text embedding.
- **Data Science**: `Pandas`, `NumPy`, `Scikit-Learn` for pipeline management and evaluation.
- **Visualization**: `Plotly` (Interactive risk gauges and timelines).
- **Deployment**: `Streamlit` (Premium Dashboard UI).
- **Reporting**: `ReportLab` (Dynamic PDF generation).

## 7. Final Result
The system achieves high classification accuracy on validation sequences while maintaining a strong correlation with ground-truth risk scores, providing a robust, data-driven tool for long-term mental health monitoring.
