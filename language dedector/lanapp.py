"""
🌍 Language Detector — Streamlit App
Loads the CNN / RNN(BiLSTM) / BERT models trained by the training script and
serves them behind a clean, modern UI.

RUN:
    streamlit run app.py

EXPECTED FILES (produced by the training script, same folder as this app):
    cnn_language_model.keras
    rnn_language_model.keras
    bert_language_model/              (folder saved via save_pretrained)
    char_tokenizer.pkl
    label_encoder.pkl
    model_config.json

The app runs in a friendly "demo mode" with clear instructions if any of
these are missing, instead of crashing.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------
# PAGE CONFIG — must be first Streamlit call
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Language Detector",
    page_icon="🌍",
    layout="centered",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# STYLE
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .main { background-color: #0f1117; }
        .block-container { padding-top: 2.5rem; padding-bottom: 3rem; max-width: 780px; }

        .app-title {
            font-size: 2.4rem;
            font-weight: 800;
            background: linear-gradient(90deg, #818cf8, #c084fc, #f472b6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0;
        }
        .app-subtitle {
            color: #9ca3af;
            font-size: 1rem;
            margin-top: 0.2rem;
            margin-bottom: 1.8rem;
        }

        .result-card {
            background: linear-gradient(135deg, rgba(99,102,241,0.12), rgba(236,72,153,0.10));
            border: 1px solid rgba(148,163,184,0.18);
            border-radius: 18px;
            padding: 1.6rem 1.8rem;
            margin-top: 1.2rem;
        }
        .result-lang {
            font-size: 2rem;
            font-weight: 800;
            color: #f8fafc;
            margin-bottom: 0.1rem;
        }
        .result-conf {
            color: #a5b4fc;
            font-size: 0.95rem;
            font-weight: 600;
        }

        .stTextArea textarea {
            border-radius: 14px !important;
            font-size: 1.05rem !important;
        }

        div.stButton > button {
            border-radius: 12px;
            font-weight: 700;
            padding: 0.55rem 1.4rem;
            border: none;
            background: linear-gradient(90deg, #6366f1, #ec4899);
            color: white;
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div.stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 18px rgba(99,102,241,0.35);
        }

        .example-chip {
            display: inline-block;
            background: rgba(148,163,184,0.10);
            border: 1px solid rgba(148,163,184,0.2);
            border-radius: 999px;
            padding: 0.3rem 0.9rem;
            margin: 0.2rem 0.3rem 0.2rem 0;
            font-size: 0.85rem;
            color: #cbd5e1;
        }

        footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# FLAG EMOJIS — cosmetic touch per language label (safe fallback = 🏳️)
# --------------------------------------------------------------------------
FLAG_MAP = {
    "English": "🇬🇧", "French": "🇫🇷", "Spanish": "🇪🇸", "Portuguese": "🇵🇹",
    "Italian": "🇮🇹", "German": "🇩🇪", "Dutch": "🇳🇱", "Russian": "🇷🇺",
    "Greek": "🇬🇷", "Arabic": "🇸🇦", "Turkish": "🇹🇷", "Hindi": "🇮🇳",
    "Tamil": "🇮🇳", "Malayalam": "🇮🇳", "Kannada": "🇮🇳", "Swedish": "🇸🇪",
    "Danish": "🇩🇰",
}

EXAMPLES = [
    "Bonjour, comment allez-vous aujourd'hui ?",
    "Hola, ¿cómo estás? Espero que tengas un buen día.",
    "Guten Tag, wie geht es Ihnen?",
    "नमस्ते, आप कैसे हैं?",
    "Today the weather is absolutely lovely.",
]

MODEL_DIR = Path(__file__).parent


# --------------------------------------------------------------------------
# CACHED LOADERS
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load whatever model artifacts are present; report what's missing."""
    status = {"cnn": False, "rnn": False, "bert": False, "tokenizer": False, "labels": False}
    artifacts = {}

    try:
        with open(MODEL_DIR / "char_tokenizer.pkl", "rb") as f:
            artifacts["char_tokenizer"] = pickle.load(f)
        status["tokenizer"] = True
    except Exception:
        pass

    try:
        with open(MODEL_DIR / "label_encoder.pkl", "rb") as f:
            artifacts["label_encoder"] = pickle.load(f)
        status["labels"] = True
    except Exception:
        pass

    try:
        with open(MODEL_DIR / "model_config.json") as f:
            artifacts["config"] = json.load(f)
    except Exception:
        artifacts["config"] = {"max_len_char_models": 200, "bert_max_len": 64}

    try:
        import tensorflow as tf
        cnn_path = MODEL_DIR / "cnn_language_model.keras"
        if cnn_path.exists():
            artifacts["cnn_model"] = tf.keras.models.load_model(cnn_path)
            status["cnn"] = True
    except Exception:
        pass

    try:
        import tensorflow as tf
        rnn_path = MODEL_DIR / "rnn_language_model.keras"
        if rnn_path.exists():
            artifacts["rnn_model"] = tf.keras.models.load_model(rnn_path)
            status["rnn"] = True
    except Exception:
        pass

    try:
        bert_path = MODEL_DIR / "bert_language_model"
        if bert_path.exists():
            from transformers import AutoTokenizer, TFAutoModelForSequenceClassification
            artifacts["bert_tokenizer"] = AutoTokenizer.from_pretrained(bert_path)
            artifacts["bert_model"] = TFAutoModelForSequenceClassification.from_pretrained(bert_path)
            status["bert"] = True
    except Exception:
        pass

    return artifacts, status


def clean_text(text: str) -> str:
    import re
    text = str(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def predict_char_model(model, text, artifacts):
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    max_len = artifacts["config"].get("max_len_char_models", 200)
    seq = artifacts["char_tokenizer"].texts_to_sequences([clean_text(text)])
    padded = pad_sequences(seq, maxlen=max_len, padding="post", truncating="post")
    probs = model.predict(padded, verbose=0)[0]
    return probs


def predict_bert(text, artifacts):
    import tensorflow as tf
    max_len = artifacts["config"].get("bert_max_len", 64)
    enc = artifacts["bert_tokenizer"](
        [clean_text(text)], truncation=True, padding="max_length",
        max_length=max_len, return_tensors="tf",
    )
    logits = artifacts["bert_model"](dict(enc)).logits[0]
    probs = tf.nn.softmax(logits).numpy()
    return probs


# --------------------------------------------------------------------------
# HEADER
# --------------------------------------------------------------------------
st.markdown('<div class="app-title">🌍 Language Detector</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">Type or paste any text — the model identifies '
    "the language in real time, across 17 languages and multiple scripts.</div>",
    unsafe_allow_html=True,
)

artifacts, status = load_artifacts()
any_model_ready = status["cnn"] or status["rnn"] or status["bert"]

# --------------------------------------------------------------------------
# SIDEBAR
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Settings")

    available_models = []
    if status["cnn"]:
        available_models.append("CNN (character-level)")
    if status["rnn"]:
        available_models.append("RNN / BiLSTM (character-level)")
    if status["bert"]:
        available_models.append("BERT (multilingual)")

    if available_models:
        model_choice = st.radio("Model", available_models, index=0)
    else:
        model_choice = None
        st.warning(
            "No trained model files found next to `app.py`.\n\n"
            "Run the training script first, then make sure these are in "
            "this folder:\n\n"
            "- `cnn_language_model.keras`\n"
            "- `rnn_language_model.keras`\n"
            "- `bert_language_model/`\n"
            "- `char_tokenizer.pkl`\n"
            "- `label_encoder.pkl`\n"
            "- `model_config.json`"
        )

    st.markdown("---")
    st.markdown("### 📊 Status")
    for name, key in [("Tokenizer", "tokenizer"), ("Label encoder", "labels"),
                       ("CNN", "cnn"), ("RNN", "rnn"), ("BERT", "bert")]:
        st.markdown(f"{'✅' if status[key] else '⬜'} {name}")

    st.markdown("---")
    st.caption("Built with Streamlit · TensorFlow · 🤗 Transformers")

# --------------------------------------------------------------------------
# MAIN INPUT
# --------------------------------------------------------------------------
if "text_input" not in st.session_state:
    st.session_state.text_input = ""

st.markdown("**Try an example:**")
cols = st.columns(len(EXAMPLES[:3]))
for i, ex in enumerate(EXAMPLES[:3]):
    if cols[i].button(ex[:22] + "…", key=f"ex_{i}", use_container_width=True):
        st.session_state.text_input = ex

text = st.text_area(
    "Enter text",
    value=st.session_state.text_input,
    height=120,
    placeholder="e.g. Bonjour tout le monde, comment ça va aujourd'hui ?",
    label_visibility="collapsed",
)

detect_clicked = st.button("🔍 Detect Language", use_container_width=True)

# --------------------------------------------------------------------------
# INFERENCE + RESULT DISPLAY
# --------------------------------------------------------------------------
if detect_clicked:
    if not text.strip():
        st.info("Type something first — even a short sentence works.")
    elif not any_model_ready or model_choice is None:
        st.error("No model is loaded, so I can't run a real prediction. "
                  "Add the trained model files (see sidebar) and reload the app.")
    else:
        with st.spinner("Detecting…"):
            try:
                if model_choice.startswith("CNN"):
                    probs = predict_char_model(artifacts["cnn_model"], text, artifacts)
                elif model_choice.startswith("RNN"):
                    probs = predict_char_model(artifacts["rnn_model"], text, artifacts)
                else:
                    probs = predict_bert(text, artifacts)

                classes = list(artifacts["label_encoder"].classes_)
                top_idx = int(np.argmax(probs))
                top_lang = classes[top_idx]
                top_conf = float(probs[top_idx])
                flag = FLAG_MAP.get(top_lang, "🏳️")

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-lang">{flag} {top_lang}</div>
                        <div class="result-conf">Confidence: {top_conf:.1%}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("#### Top predictions")
                order = np.argsort(probs)[::-1][:5]
                df = pd.DataFrame({
                    "Language": [f"{FLAG_MAP.get(classes[i], '🏳️')} {classes[i]}" for i in order],
                    "Confidence": [float(probs[i]) for i in order],
                })
                st.bar_chart(df.set_index("Language"), horizontal=True, use_container_width=True)

            except Exception as e:
                st.error(f"Prediction failed: {e}")

# --------------------------------------------------------------------------
# FOOTER NOTE
# --------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "Tip: run all three models (CNN, RNN, BERT) from the training notebook first — "
    "this app will auto-detect whichever saved model files are present."
)