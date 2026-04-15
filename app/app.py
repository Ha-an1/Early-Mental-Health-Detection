"""
app.py
Streamlit application for AI-Based Early Mental Health Risk Detection from Text.

Sections:
  1. 📓 Daily Journal  – Add daily diary entries (up to 25 days)
  2. 📊 Risk Dashboard – Current risk score gauge + state badge + trend
  3. 📈 Risk Timeline  – Plotly line chart of accumulated risk over all entries
  4. 🛡️ Safety Guidance – Escalating guidance based on predicted risk state

Run from project root:
    streamlit run app/app.py
"""
import os, sys
import torch
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from datetime import datetime

# ── Path setup ────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from model.lstm_model import MentalHealthModel
from model.embedder   import embed_texts

# ── Constants ─────────────────────────────────────────────────────
MODEL_PATH   = os.path.join(ROOT, 'model', 'saved', 'best_model.pt')
DEVICE       = 'cuda' if torch.cuda.is_available() else 'cpu'
STATE_LABELS = ['Low Risk', 'Mild Risk', 'Moderate Risk', 'High Risk']
STATE_COLORS = ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c']
STATE_EMOJIS = ['🟢', '🟡', '🟠', '🔴']
MAX_DAYS     = 25

GUIDANCE = {
    0: {
        'title':   '✅ You are doing well',
        'message': (
            "Your entries indicate a stable and healthy mental state. Keep nurturing "
            "your well-being through regular sleep, physical activity, and meaningful "
            "social connections. Celebrate the small wins in your day!"
        ),
        'color': '#2ecc71',
    },
    1: {
        'title':   '💛 Mild Stress Detected',
        'message': (
            "You seem to be experiencing some mild stress or unease. This is common "
            "and manageable. Consider:\n"
            "- Talking to a friend or family member about what's on your mind\n"
            "- Taking short breaks and practicing deep breathing\n"
            "- Limiting news and social media if they're causing anxiety\n"
            "- Maintaining a consistent sleep schedule"
        ),
        'color': '#f1c40f',
    },
    2: {
        'title':   '🟠 Moderate Risk – Take Action',
        'message': (
            "Your entries suggest a moderate level of emotional distress. Please don't "
            "carry this alone. Reach out to someone you trust. If things feel heavy:\n"
            "- **iCall (India):** 9152987821\n"
            "- **Vandrevala Foundation:** 1860-2662-345 (24×7)\n"
            "- Consider speaking with a counselor or therapist soon."
        ),
        'color': '#e67e22',
    },
    3: {
        'title':   '🔴 High Risk – Please Seek Help',
        'message': (
            "⚠️ **Your entries indicate significant distress.** You are not alone, "
            "and help is available right now.\n\n"
            "**Please contact a crisis helpline immediately:**\n"
            "- **iCall (India):** 9152987821\n"
            "- **Vandrevala Foundation:** 1860-2662-345 (24×7)\n"
            "- **NIMHANS (Bengaluru):** 080-46110007\n"
            "- **International Association for Suicide Prevention:** https://www.iasp.info/resources/Crisis_Centres/\n\n"
            "If you are in immediate danger, please call emergency services (112 in India)."
        ),
        'color': '#e74c3c',
    },
}

# ── Model loading (cached) ─────────────────────────────────────────
@st.cache_resource(show_spinner="Loading Mental Health Detection model…")
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    model = MentalHealthModel().to(DEVICE)
    ckpt  = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model


def predict(model, texts: list[str]):
    """
    Given a list of diary text entries, return:
        state (int), risk_trajectory (list[float 0-100]), confidence (float), xai_data (dict)
    """
    embs   = embed_texts(texts)
    emb_t  = torch.tensor(embs, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        logits, risk_traj = model(emb_t)
        # Extract alpha/beta from TRA layer (sigmoid of parameters)
        alpha = torch.sigmoid(model.tra.alpha_raw).item()
        beta  = torch.sigmoid(model.tra.beta_raw).item()

    state      = int(logits.argmax(dim=-1).item())
    risk_scores = (risk_traj.squeeze(0).cpu().numpy() * 100).tolist()
    confidence  = float(torch.softmax(logits, dim=-1).max().item()) * 100
    
    # XAI: Calculate contribution for the *latest* step
    # Current Score = alpha * Prev_Score + beta * Update
    # (Simplified for visualization: show ratio of history vs new input)
    prev_risk = risk_scores[-2] if len(risk_scores) > 1 else 0.0
    curr_risk = risk_scores[-1]
    
    history_contrib = alpha * prev_risk
    # Ensure current risk is higher than 0 to avoid div by zero in UI
    new_input_contrib = max(0, curr_risk - history_contrib)
    
    xai_data = {
        'alpha': alpha,
        'beta':  beta,
        'history_pct': (history_contrib / curr_risk * 100) if curr_risk > 0 else 0,
        'new_input_pct': (new_input_contrib / curr_risk * 100) if curr_risk > 0 else 0,
        'is_recovering': curr_risk < prev_risk if len(risk_scores) > 1 else False
    }
    
    return state, risk_scores, confidence, xai_data


# ── Gauge chart helper ─────────────────────────────────────────────
def make_gauge(risk_value: float, state: int):
    color = STATE_COLORS[state]
    fig = go.Figure(go.Indicator(
        mode   = "gauge+number+delta",
        value  = risk_value,
        delta  = {'reference': 50, 'increasing': {'color': '#e74c3c'}, 'decreasing': {'color': '#2ecc71'}},
        number = {'suffix': " / 100", 'font': {'size': 28}},
        title  = {'text': f"Current Risk Score<br><span style='color:{color};font-size:16px'>{STATE_EMOJIS[state]} {STATE_LABELS[state]}</span>", 'font': {'size': 16}},
        gauge  = {
            'axis': {'range': [0, 100], 'tickwidth': 1},
            'bar':  {'color': color, 'thickness': 0.3},
            'steps': [
                {'range': [0,  25], 'color': '#d5f5e3'},
                {'range': [25, 50], 'color': '#fef9e7'},
                {'range': [50, 75], 'color': '#fdebd0'},
                {'range': [75,100], 'color': '#fadbd8'},
            ],
            'threshold': {'line': {'color': '#2d3436', 'width': 4}, 'thickness': 0.8, 'value': risk_value},
        },
    ))
    fig.update_layout(height=280, margin=dict(t=60, b=10, l=30, r=30),
                      paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    return fig


def make_timeline(days: list[int], risk_scores: list[float], state: int):
    color = STATE_COLORS[state]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=days, y=risk_scores,
        mode='lines+markers',
        name='TRA Risk Score',
        line=dict(color=color, width=3),
        marker=dict(size=8, color=color, line=dict(color='white', width=2)),
        fill='tozeroy',
        fillcolor=f'rgba{tuple(list(bytes.fromhex(color.lstrip("#"))) + [30])}',
    ))
    # Risk zone bands
    fig.add_hrect(y0=0,  y1=25,  fillcolor='#2ecc71', opacity=0.06, line_width=0, annotation_text='Low',      annotation_position='right')
    fig.add_hrect(y0=25, y1=50,  fillcolor='#f1c40f', opacity=0.06, line_width=0, annotation_text='Mild',     annotation_position='right')
    fig.add_hrect(y0=50, y1=75,  fillcolor='#e67e22', opacity=0.06, line_width=0, annotation_text='Moderate', annotation_position='right')
    fig.add_hrect(y0=75, y1=100, fillcolor='#e74c3c', opacity=0.08, line_width=0, annotation_text='High',     annotation_position='right')

    fig.update_layout(
        title=dict(text="Risk Trajectory Over Time", font=dict(size=16)),
        xaxis=dict(title="Day", tickmode='linear', tick0=1, dtick=1, gridcolor='#ecf0f1'),
        yaxis=dict(title="Risk Score (0–100)", range=[0, 105], gridcolor='#ecf0f1'),
        height=360,
        margin=dict(t=50, b=40, l=60, r=80),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(x=0, y=1.1, orientation='h'),
    )
    return fig


# ── Page config & global CSS ───────────────────────────────────────
st.set_page_config(
    page_title="AI-Based Early Mental Health Risk Detection from Text",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Dark sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #1a1a2e 0%, #16213e 100%);
    color: #ecf0f1;
}
section[data-testid="stSidebar"] * { color: #ecf0f1 !important; }

/* Main header */
.mh-header {
    background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
    color: white;
    padding: 2rem 2.5rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
}
.mh-header h1 { margin: 0; font-size: 2rem; font-weight: 700; letter-spacing: -0.5px; }
.mh-header p  { margin: 0.5rem 0 0; opacity: 0.85; font-size: 1rem; }

/* Cards */
.metric-card {
    background: white;
    border-radius: 12px;
    padding: 1.25rem;
    box-shadow: 0 2px 12px rgba(0,0,0,0.08);
    border-left: 4px solid;
    margin-bottom: 1rem;
}

/* Entry list */
.entry-item {
    background: #f8f9fa;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.5rem;
    border-left: 3px solid;
    font-size: 0.88rem;
    line-height: 1.5;
    color: #2c3e50; /* Dark color for readability */
}

/* Guidance box */
.guidance-box {
    border-radius: 12px;
    padding: 1.5rem;
    margin-top: 1rem;
}

/* Remove default padding on main block */
.block-container { padding-top: 1.5rem; }
</style>
""", unsafe_allow_html=True)


# ── Session state init ─────────────────────────────────────────────
if 'entries'  not in st.session_state: st.session_state.entries   = []
if 'states'   not in st.session_state: st.session_state.states    = []
if 'risks'    not in st.session_state: st.session_state.risks     = []
if 'traj_all' not in st.session_state: st.session_state.traj_all  = []


# ── Load model ────────────────────────────────────────────────────
model = load_model()

# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 TARP")
    st.markdown("**Temporal Mental Health Risk Assessment**")
    st.markdown("---")

    st.markdown("### How It Works")
    st.markdown(
        "Enter your daily diary entries below. The LSTM + Temporal Risk "
        "Accumulation (TRA) model analyses your entries as a **sequence**, "
        "capturing how your mental state evolves over time."
    )
    st.markdown("---")

    st.markdown("### Risk States")
    for i, (label, color, emoji) in enumerate(zip(STATE_LABELS, STATE_COLORS, STATE_EMOJIS)):
        st.markdown(
            f"<div style='display:flex;align-items:center;margin:4px 0'>"
            f"<span style='font-size:1.2rem'>{emoji}</span>"
            f"<span style='margin-left:8px;color:{color};font-weight:600'>{label}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    day_count = len(st.session_state.entries)
    st.markdown(f"**Entries recorded:** {day_count} / {MAX_DAYS}")
    if day_count > 0:
        st.progress(day_count / MAX_DAYS)

    if st.button("🗑️ Reset Session", width='stretch', type="secondary"):
        for key in ['entries', 'states', 'risks', 'traj_all']:
            st.session_state[key] = []
        st.rerun()

# ── Header ────────────────────────────────────────────────────────
st.markdown("""
<div class="mh-header">
    <h1>🧠AI-Based Mental Health Risk Detection</h1>
    <p>An LSTM + Temporal Risk Accumulation (TRA) framework for sequential mental health monitoring</p>
</div>
""", unsafe_allow_html=True)

# ── Model not found warning ────────────────────────────────────────
if model is None:
    st.warning(
        "⚠️ **No trained model found.** Please run the training script first:\n\n"
        "```bash\npython -m model.train\n```\n\n"
        "The app will preview the UI in demo mode with simulated predictions.",
        icon="⚠️",
    )

# ── Tabs ──────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📓 Daily Journal", "📊 Risk Dashboard", "📈 Risk Timeline", "📂 Simulation Mode"])

# ═══════════════════════════════════════════════════════════════════
# TAB 1 – Daily Journal
# ═══════════════════════════════════════════════════════════════════
with tab1:
    col_form, col_hist = st.columns([1.1, 0.9], gap="large")

    with col_form:
        st.markdown("### ✏️ Add Today's Entry")
        day_num  = len(st.session_state.entries) + 1

        if day_num > MAX_DAYS:
            st.info(f"You have reached the maximum of {MAX_DAYS} entries. Reset to start again.", icon="ℹ️")
        else:
            st.markdown(
                f"<div style='color:#7f8c8d;margin-bottom:0.25rem;font-size:0.9rem'>"
                f"Day {day_num} of {MAX_DAYS}</div>",
                unsafe_allow_html=True,
            )
            entry_text = st.text_area(
                label="How are you feeling today? Write freely…",
                height=200,
                placeholder=(
                    "e.g. 'Felt exhausted today even before the day started. "
                    "Didn't feel like talking to anyone. Just wanted to stay in bed…'"
                ),
                key="entry_input",
                label_visibility="collapsed",
            )

            submit = st.button("➕ Submit Entry", type="primary", width='stretch')

            if submit:
                if not entry_text.strip():
                    st.error("Please write something before submitting.", icon="❌")
                else:
                    st.session_state.entries.append(entry_text.strip())

                    if model is not None:
                        state, risk_traj, conf, xai = predict(model, st.session_state.entries)
                    else:
                        # Demo mode
                        n    = len(st.session_state.entries)
                        state = min(n // 7, 3)
                        risk_traj = [min(10 + i * 3.5, 100) for i in range(n)]
                        conf = 75.0
                        xai  = {'history_pct': 80, 'new_input_pct': 20, 'is_recovering': False}

                    current_risk = risk_traj[-1]
                    st.session_state.states.append(state)
                    st.session_state.risks.append(current_risk)
                    st.session_state.traj_all = risk_traj

                    color = STATE_COLORS[state]
                    st.success(
                        f"Entry for **Day {len(st.session_state.entries)}** recorded!  "
                        f"Current state: **{STATE_EMOJIS[state]} {STATE_LABELS[state]}**  |  "
                        f"Risk score: **{current_risk:.1f}**  |  Confidence: **{conf:.1f}%**",
                        icon="✅",
                    )
                    st.rerun()

    with col_hist:
        st.markdown("### 📋 Entry History")
        if not st.session_state.entries:
            st.markdown(
                "<div style='color:#95a5a6;text-align:center;padding:2rem;font-size:0.95rem'>"
                "No entries yet. Write your first diary entry on the left."
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            for i, (text, state, risk) in enumerate(
                zip(
                    reversed(st.session_state.entries),
                    reversed(st.session_state.states),
                    reversed(st.session_state.risks),
                )
            ):
                day_label = len(st.session_state.entries) - i
                color = STATE_COLORS[state]
                preview = text[:120] + "…" if len(text) > 120 else text
                st.markdown(
                    f"<div class='entry-item' style='border-left-color:{color}'>"
                    f"<span style='font-weight:600;color:{color}'>Day {day_label}</span>"
                    f"  <span style='color:#95a5a6;font-size:0.8rem'>{STATE_EMOJIS[state]} {STATE_LABELS[state]} · {risk:.1f}</span>"
                    f"<br>{preview}</div>",
                    unsafe_allow_html=True,
                )


# ═══════════════════════════════════════════════════════════════════
# TAB 2 – Risk Dashboard
# ═══════════════════════════════════════════════════════════════════
with tab2:
    if not st.session_state.entries:
        st.info("Submit at least one diary entry to see your risk dashboard.", icon="ℹ️")
    else:
        current_state  = st.session_state.states[-1]
        current_risk   = st.session_state.risks[-1]
        prev_risk      = st.session_state.risks[-2] if len(st.session_state.risks) > 1 else current_risk
        trend_delta    = current_risk - prev_risk
        trend_label    = "↑ Increasing" if trend_delta > 1 else ("↓ Decreasing" if trend_delta < -1 else "→ Stable")
        trend_color    = "#e74c3c" if trend_delta > 1 else ("#2ecc71" if trend_delta < -1 else "#7f8c8d")

        col_g, col_stats = st.columns([1.2, 0.8], gap="large")

        with col_g:
            st.plotly_chart(make_gauge(current_risk, current_state), width='stretch')

        with col_stats:
            st.markdown("### 📊 Metrics")

            st.markdown(
                f"<div class='metric-card' style='border-left-color:{STATE_COLORS[current_state]}'>"
                f"<div style='font-size:0.8rem;color:#95a5a6;text-transform:uppercase;letter-spacing:0.05em'>Current State</div>"
                f"<div style='font-size:1.5rem;font-weight:700;color:{STATE_COLORS[current_state]}'>"
                f"{STATE_EMOJIS[current_state]} {STATE_LABELS[current_state]}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            st.markdown(
                f"<div class='metric-card' style='border-left-color:{trend_color}'>"
                f"<div style='font-size:0.8rem;color:#95a5a6;text-transform:uppercase;letter-spacing:0.05em'>Trend</div>"
                f"<div style='font-size:1.4rem;font-weight:600;color:{trend_color}'>{trend_label}</div>"
                f"<div style='font-size:0.85rem;color:#7f8c8d'>Δ {trend_delta:+.1f} from previous day</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            st.markdown(
                f"<div class='metric-card' style='border-left-color:#3498db'>"
                f"<div style='font-size:0.8rem;color:#95a5a6;text-transform:uppercase;letter-spacing:0.05em'>Days Logged</div>"
                f"<div style='font-size:1.4rem;font-weight:600;color:#3498db'>"
                f"{len(st.session_state.entries)} / {MAX_DAYS}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            # State history distribution
            if len(st.session_state.states) >= 3:
                from collections import Counter
                counts = Counter(st.session_state.states)
                st.markdown("**State Distribution (all entries)**")
                for s_idx in range(4):
                    cnt = counts.get(s_idx, 0)
                    pct = cnt / len(st.session_state.states)
                    st.markdown(
                        f"<div style='display:flex;align-items:center;gap:8px;margin:4px 0'>"
                        f"<span style='width:90px;font-size:0.82rem;color:{STATE_COLORS[s_idx]}'>{STATE_LABELS[s_idx]}</span>"
                        f"<div style='flex:1;background:#ecf0f1;border-radius:4px;height:8px;overflow:hidden'>"
                        f"<div style='width:{pct*100:.0f}%;height:100%;background:{STATE_COLORS[s_idx]};border-radius:4px'></div>"
                        f"</div>"
                        f"<span style='font-size:0.82rem;color:#7f8c8d'>{cnt}</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

            # XAI Breakdown
            if len(st.session_state.entries) > 0:
                st.markdown("---")
                st.markdown("### 🧠 Model Decision Insight")
                
                if model:
                    _, _, _, xai = predict(model, st.session_state.entries)
                else:
                    xai = {'history_pct': 70, 'new_input_pct': 30, 'is_recovering': False, 'alpha': 0.85}
                
                c1, c2 = st.columns(2)
                c1.write(f"**Historical Carry-over**: {xai['history_pct']:.0f}%")
                c1.progress(xai['history_pct']/100)
                c2.write(f"**New Entry Signal**: {xai['new_input_pct']:.0f}%")
                c2.progress(xai['new_input_pct']/100)
                
                insight = "Recuperation detected." if xai['is_recovering'] else "Accumulated distress."
                st.caption(f"**Explanation:** {insight} The model currently retains {xai.get('alpha', 0.85)*100:.0f}% of your emotional history while updating with new input.")

        # Safety Guidance
        st.markdown("---")
        g = GUIDANCE[current_state]
        st.markdown(
            f"<div class='guidance-box' style='background:{g['color']}18;border:1.5px solid {g['color']}44'>"
            f"<h3 style='color:{g['color']};margin-top:0'>{g['title']}</h3>"
            f"<div style='white-space:pre-wrap;line-height:1.7'>{g['message']}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════════════════════════════════
# TAB 3 – Risk Timeline
# ═══════════════════════════════════════════════════════════════════
with tab3:
    if not st.session_state.traj_all:
        st.info("Submit diary entries to view your risk timeline.", icon="ℹ️")
    else:
        days         = list(range(1, len(st.session_state.traj_all) + 1))
        current_state = st.session_state.states[-1]
        timeline_fig  = make_timeline(days, st.session_state.traj_all, current_state)
        st.plotly_chart(timeline_fig, width='stretch')

        # State transition markers
        if len(st.session_state.states) >= 2:
            st.markdown("#### State Transitions")
            cols = st.columns(min(len(st.session_state.states), 8))
            for i, (s, r) in enumerate(zip(st.session_state.states, st.session_state.risks)):
                with cols[i % len(cols)]:
                    st.markdown(
                        f"<div style='text-align:center;padding:6px;background:{STATE_COLORS[s]}22;"
                        f"border-radius:8px;border:1px solid {STATE_COLORS[s]}66;margin:2px'>"
                        f"<div style='font-size:1.2rem'>{STATE_EMOJIS[s]}</div>"
                        f"<div style='font-size:0.7rem;color:{STATE_COLORS[s]};font-weight:600'>Day {i+1}</div>"
                        f"<div style='font-size:0.72rem;color:#7f8c8d'>{r:.0f}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

        # Statistical summary
        risk_arr = np.array(st.session_state.traj_all)
        st.markdown("---")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Peak Risk",    f"{risk_arr.max():.1f}")
        m2.metric("Avg Risk",     f"{risk_arr.mean():.1f}")
        m3.metric("Min Risk",     f"{risk_arr.min():.1f}")
        m4.metric("Latest Risk",  f"{risk_arr[-1]:.1f}")


# ═══════════════════════════════════════════════════════════════════
# TAB 4 – Simulation Mode
# ═══════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### 📂 Bulk Simulation")
    st.markdown(
        "Upload a `.csv` or `.txt` file with diary entries to simulate a 25-day "
        "progression. The model will analyze each entry sequentially."
    )

    uploaded_file = st.file_uploader("Choose a file", type=['csv', 'txt'])
    
    if uploaded_file is not None:
        if uploaded_file.name.endswith('.csv'):
            # Manually parse CSV to handle commas in text field more gracefully
            lines = [line.decode('utf-8').strip() for line in uploaded_file if line.strip()]
            header = lines[0].split(',')
            sim_texts = []
            for line in lines[1:]:
                # U202,1,Text with commas,35.22,1
                parts = line.split(',')
                if len(parts) >= 5:
                    # Everything between second and second-to-last comma is the text
                    # (Assuming user_id, day, .... , score, state)
                    text_parts = parts[2:-2]
                    sim_texts.append(",".join(text_parts).strip('"'))
        else:
            sim_texts = [line.decode('utf-8').strip() for line in uploaded_file if line.strip()]

        if sim_texts:
            st.info(f"Loaded {len(sim_texts)} entries. Ready to simulate.", icon="ℹ️")
            sim_speed = st.slider("Simulation Speed (seconds per day)", 0.1, 2.0, 0.5)
            
            if st.button("🚀 Start Simulation", type="primary", width='stretch'):
                # Clear previous session for simulation
                st.session_state.entries  = []
                st.session_state.states   = []
                st.session_state.risks    = []
                st.session_state.traj_all = []

                progress_bar = st.progress(0)
                status_text  = st.empty()
                
                col_sim_left, col_sim_right = st.columns([1, 1], gap="medium")
                with col_sim_left:
                    plot_spot = st.empty()
                with col_sim_right:
                    st.markdown("#### 🕒 Simulation Stream")
                    stream_spot = st.container(height=650)
                
                import time
                for i, text in enumerate(sim_texts[:MAX_DAYS]):
                    day = i + 1
                    status_text.markdown(f"**Simulating Day {day}...**")
                    
                    st.session_state.entries.append(text)
                    if model is not None:
                        state, risk_traj, conf, xai = predict(model, st.session_state.entries)
                    else:
                        n = len(st.session_state.entries)
                        state = min(n // 7, 3)
                        risk_traj = [min(10 + j * 3.5, 100) for j in range(n)]
                        xai = {'history_pct': 85, 'new_input_pct': 15, 'is_recovering': False}
                    
                    current_risk = risk_traj[-1]
                    st.session_state.states.append(state)
                    st.session_state.risks.append(current_risk)
                    st.session_state.traj_all = risk_traj
                    
                    # Update plot
                    fig = make_timeline(list(range(1, day + 1)), risk_traj, state)
                    plot_spot.plotly_chart(fig, width='stretch', key=f"sim_plot_{i}")
                    
                    # Update streaming list (simplified as per user request)
                    with stream_spot:
                        color = STATE_COLORS[state]
                        st.markdown(
                            f"<div class='entry-item' style='border-left-color:{color};margin-bottom:12px;padding:12px;color:#2c3e50'>"
                            f"<div style='display:flex;justify-content:space-between;align-items:center'>"
                            f"<span style='font-weight:700;color:{color}'>Day {day}</span>"
                            f"<span style='font-size:0.75rem;background:{color}22;padding:2px 8px;border-radius:4px;color:{color};font-weight:600'>{STATE_LABELS[state]}</span>"
                            f"</div>"
                            f"<div style='margin:4px 0;font-size:1.15rem;font-weight:700;color:#1a1a2e'>Risk: {current_risk:.1f}</div>"
                            f"<div style='font-size:0.95rem;color:#2c3e50;line-height:1.4'>\"{text}\"</div>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                    
                    progress_bar.progress(day / min(len(sim_texts), MAX_DAYS))
                    time.sleep(sim_speed)

                status_text.success("Simulation Complete!", icon="✅")
                st.balloons()
                
                # --- Post-Simulation Report Logic ---
                st.markdown("---")
                st.markdown("### 📝 Post-Simulation Report")
                
                # Analysis
                risk_arr = np.array(st.session_state.risks)
                initial_risk = risk_arr[0]
                final_risk   = risk_arr[-1]
                peak_risk    = risk_arr.max()
                peak_day     = int(np.argmax(risk_arr)) + 1
                trend        = "Recovery" if final_risk < initial_risk - 10 else ("Deterioration" if final_risk > initial_risk + 10 else "Stable")
                
                report_text = f"""
## Executive Summary
Over the 25-day simulation, the user's mental health risk profile showed a **{trend.upper()}** trend. 
The risk started at **{initial_risk:.1f}** and ended at **{final_risk:.1f}**. 
A peak risk level of **{peak_risk:.1f}** was observed around **Day {peak_day}**.

## Series of Events
"""
                # Phase Detection
                phases = []
                current_state = st.session_state.states[0]
                start_day = 1
                for i, s in enumerate(st.session_state.states):
                    if s != current_state or i == len(st.session_state.states)-1:
                        phases.append((start_day, i+1, current_state))
                        current_state = s
                        start_day = i+1
                
                for start, end, s in phases:
                    report_text += f"- **Days {start}-{end}:** Maintained a **{STATE_LABELS[s]}** profile. "
                    if s >= 2: report_text += "This period showed signs of increasing emotional load. "
                    elif s == 0: report_text += "This was a period of relative stability. "
                    report_text += "\n"
                
                report_text += f"\n## Final Assessment\nThe simulation concludes with a **{STATE_LABELS[st.session_state.states[-1]]}** status. "
                report_text += GUIDANCE[st.session_state.states[-1]]['message']
                
                st.markdown(report_text)

                # PDF Generation using reportlab
                def generate_pdf_report(report_md, history):
                    from io import BytesIO
                    from reportlab.lib.pagesizes import letter
                    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
                    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
                    from reportlab.lib import colors

                    buffer = BytesIO()
                    doc = SimpleDocTemplate(buffer, pagesize=letter)
                    styles = getSampleStyleSheet()
                    elements = []

                    # Title
                    elements.append(Paragraph("TARP - Mental Health Risk Assessment Report", styles['Title']))
                    elements.append(Spacer(1, 12))
                    
                    # Content
                    for line in report_md.split('\n'):
                        if line.startswith('## '):
                            elements.append(Paragraph(line.replace('## ', ''), styles['Heading2']))
                        elif line.startswith('- '):
                            elements.append(Paragraph(line, styles['BodyText']))
                        elif line.strip():
                            elements.append(Paragraph(line, styles['BodyText']))
                        elements.append(Spacer(1, 6))

                    # Timeline Table
                    elements.append(Spacer(1, 12))
                    elements.append(Paragraph("Detailed Risk Timeline", styles['Heading3']))
                    data = [['Day', 'Risk Score', 'State']]
                    for i, (r, s) in enumerate(zip(st.session_state.risks, st.session_state.states)):
                        data.append([i+1, f"{r:.1f}", STATE_LABELS[s]])
                    
                    t = Table(data, colWidths=[50, 100, 150])
                    t.setStyle(TableStyle([
                        ('BACKGROUND', (0,0), (-1,0), colors.grey),
                        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
                        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
                        ('GRID', (0,0), (-1,-1), 1, colors.black)
                    ]))
                    elements.append(t)
                    
                    doc.build(elements)
                    return buffer.getvalue()

                pdf_data = generate_pdf_report(report_text, st.session_state.entries)
                st.download_button(
                    label="📥 Download Full Report (PDF)",
                    data=pdf_data,
                    file_name="TARP_Assessment_Report.pdf",
                    mime="application/pdf",
                    width='stretch'
                )
