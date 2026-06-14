"""
app.py

Streamlit dashboard for interactive real-time visualization of BERT word
embeddings in 3D (PCA-reduced) space.

Usage:
    streamlit run app.py
"""

import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pandas as pd
from embedding_engine import get_word_embeddings, reduce_to_3d, predict_next_words

# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BERT Embedding Explorer",
    page_icon="🧬",
    layout="wide",
)

# ──────────────────────────────────────────────────────────────────────────────
# Sidebar controls
# ──────────────────────────────────────────────────────────────────────────────
st.sidebar.title("Controls")

compare_mode = st.sidebar.checkbox("Enable sentence comparison", value=False)

def render_sentence_input(key: str, default: str):
    """Render a text area for a single sentence."""
    return st.sidebar.text_area(
        label=key,
        value=default,
        height=80,
        key=key,
    )

if compare_mode:
    sentence_a = render_sentence_input("Sentence A", "The bank of the river was flooded.")
    sentence_b = render_sentence_input("Sentence B", "I went to the bank to withdraw money.")
else:
    sentence_a = render_sentence_input("Input sentence", "Machine learning is fascinating.")
    sentence_b = None

show_labels = st.sidebar.checkbox("Show word labels", value=True)
point_size = st.sidebar.slider("Point size", min_value=4, max_value=20, value=10)

# ──────────────────────────────────────────────────────────────────────────────
# Helper: build 3D scatter trace
# ──────────────────────────────────────────────────────────────────────────────
COLOR_A = "#636EFA"  # Plotly default blue
COLOR_B = "#EF553B"  # Plotly default red


def build_trace(coords, words, color, name):
    """Create a Plotly Scatter3d trace."""
    if coords.shape[0] == 0:
        return go.Scatter3d()

    text = words if show_labels else [""] * len(words)

    return go.Scatter3d(
        x=coords[:, 0],
        y=coords[:, 1],
        z=coords[:, 2],
        mode="markers+text" if show_labels else "markers",
        text=text,
        textposition="top center",
        textfont=dict(size=10, color=color),
        marker=dict(size=point_size, color=color, opacity=0.9, line=dict(width=0.5, color="DarkSlateGrey")),
        name=name,
        hovertemplate="<b>%{text}</b><br>x: %{x:.3f}<br>y: %{y:.3f}<br>z: %{z:.3f}<extra></extra>",
    )


# ──────────────────────────────────────────────────────────────────────────────
# Main layout
# ──────────────────────────────────────────────────────────────────────────────
st.title("BERT Word Embedding Visualizer")
st.markdown(
    """
    This dashboard visualises **word-level BERT embeddings** in real time.
    Type a sentence (or two, in comparison mode) and watch the 3D PCA plot
    update automatically.
    """
)

# ──────────────────────────────────────────────────────────────────────────────
# Compute embeddings & PCA
# ──────────────────────────────────────────────────────────────────────────────
embeddings_list = []
labels_list = []
sentences = []

# Sentence A
if sentence_a.strip():
    try:
        words_a, emb_a = get_word_embeddings(sentence_a)
        embeddings_list.append(emb_a)
        labels_list.append(words_a)
        sentences.append("A")
    except Exception as e:
        st.error(f"Error processing Sentence A: {e}")

# Sentence B
if compare_mode and sentence_b and sentence_b.strip():
    try:
        words_b, emb_b = get_word_embeddings(sentence_b)
        embeddings_list.append(emb_b)
        labels_list.append(words_b)
        sentences.append("B")
    except Exception as e:
        st.error(f"Error processing Sentence B: {e}")

if not embeddings_list:
    st.info("Enter a sentence in the sidebar to begin.")
    st.stop()

# Reduce to 3D using a single PCA when comparing, so vectors share the same space.
coords_list, labels_list, total_var = reduce_to_3d(
    embeddings_list, labels_list=labels_list, fit_on_combined=compare_mode
)

# ──────────────────────────────────────────────────────────────────────────────
# Build Plotly figure
# ──────────────────────────────────────────────────────────────────────────────
traces = []
for idx, (coords, words) in enumerate(zip(coords_list, labels_list)):
    color = COLOR_A if sentences[idx] == "A" else COLOR_B
    name = f"Sentence {sentences[idx]} ({len(words)} words)"
    traces.append(build_trace(coords, words, color, name))

layout = go.Layout(
    title=dict(
        text=(
            f"3D PCA of BERT word embeddings"
            f"<br><sup>Explained variance: {total_var:.2%}</sup>"
        ),
        x=0.5,
    ),
    scene=dict(
        xaxis=dict(title="PC 1", showbackground=False, gridcolor="lightgrey"),
        yaxis=dict(title="PC 2", showbackground=False, gridcolor="lightgrey"),
        zaxis=dict(title="PC 3", showbackground=False, gridcolor="lightgrey"),
        aspectmode="cube",
    ),
    margin=dict(l=0, r=0, b=0, t=50),
    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    paper_bgcolor="white",
    plot_bgcolor="white",
    height=700,
)

fig = go.Figure(data=traces, layout=layout)
st.plotly_chart(fig, use_container_width=True)

# ──────────────────────────────────────────────────────────────────────────────
# Next-word prediction
# ──────────────────────────────────────────────────────────────────────────────
st.divider()
st.header("Next-Word Prediction")
st.markdown(
    """
    The masked language model predicts the most likely next word(s) for the
    primary sentence.  A `[MASK]` token is appended internally; the probabilities
    below are extracted at that position.
    """
)

# Use Sentence A (or the single input) as the target for next-word prediction.
target_sentence = sentence_a.strip()

if target_sentence:
    try:
        predictions = predict_next_words(target_sentence, top_k=5)
        pred_df = pd.DataFrame(
            predictions, columns=["Word", "Probability (%)"]
        ).sort_values("Probability (%)", ascending=True)

        col_left, col_right = st.columns([2, 3])
        with col_left:
            st.dataframe(
                pred_df.sort_values("Probability (%)", ascending=False),
                use_container_width=True,
                hide_index=True,
            )
        with col_right:
            # Horizontal bar chart using Plotly for a polished look.
            chart_fig = go.Figure(
                go.Bar(
                    x=pred_df["Probability (%)"],
                    y=pred_df["Word"],
                    orientation="h",
                    marker=dict(color="#636EFA"),
                    text=[f"{p:.2f}%" for p in pred_df["Probability (%)"]],
                    textposition="outside",
                )
            )
            chart_fig.update_layout(
                xaxis_title="Probability (%)",
                yaxis_title="",
                margin=dict(l=10, r=10, b=10, t=10),
                height=300,
                paper_bgcolor="white",
                plot_bgcolor="white",
            )
            st.plotly_chart(chart_fig, use_container_width=True)
    except Exception as e:
        st.error(f"Error predicting next words: {e}")
else:
    st.info("Type a sentence above to see next-word predictions.")

# ──────────────────────────────────────────────────────────────────────────────
# Optional raw-data expander
# ──────────────────────────────────────────────────────────────────────────────
with st.expander("Show raw data"):
    for idx, (words, coords) in enumerate(zip(labels_list, coords_list)):
        st.subheader(f"Sentence {sentences[idx]}")
        df_data = {"word": words, "x": coords[:, 0], "y": coords[:, 1], "z": coords[:, 2]}
        st.write(df_data)
