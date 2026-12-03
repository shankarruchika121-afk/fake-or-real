import os
import pickle
import gdown
import streamlit as st
import torch

# ---------------------------------------------------------------- page setup
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

FILE_ID = "11rSUM0Piwsox2tchD5fo-ML-AMxsPXka"   # the part between /d/ and /view in your Drive link
MODEL_PATH = "bert_fake_news.pkl"                  # downloaded automatically on first run

EXAMPLES = {
    "🧪 Sample 1": (
        "Miracle cure discovered",
        "Scientists confirm that drinking bleach cures all diseases, but the government is hiding the truth from you. Share before it gets deleted!",
    ),
    "🏦 Sample 2": (
        "Central bank cuts interest rates",
        "The central bank announced a 0.25% interest rate cut on Wednesday after its policy meeting, citing slowing inflation and softer job growth.",
    ),
}

# ---------------------------------------------------------------- styling
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 780px;}
    .hero {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%);
        padding: 2rem 1.5rem; border-radius: 18px; color: white;
        text-align: center; margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(79,70,229,0.25);
    }
    .hero h1 {margin: 0; font-size: 2.2rem; color: white;}
    .hero p  {margin: 0.4rem 0 0 0; opacity: 0.92; font-size: 1.02rem;}
    .result {
        border-radius: 16px; padding: 1.4rem; text-align: center;
        margin: 1rem 0; border: 2px solid;
    }
    .result.fake {background: #fef2f2; border-color: #ef4444; color: #991b1b;}
    .result.real {background: #f0fdf4; border-color: #22c55e; color: #166534;}
    .result .big {font-size: 2rem; font-weight: 800; margin: 0;}
    .result .sub {font-size: 1rem; margin: 0.3rem 0 0 0;}
    .stButton > button {
        border-radius: 12px; font-weight: 600; padding: 0.6rem 1rem;
    }
    .footer {text-align:center; color:#6b7280; font-size:0.82rem; margin-top:2rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- model
@st.cache_resource(show_spinner="Downloading and loading the model (first run only)...")
def load_bundle(path):
    if not os.path.exists(path):
        gdown.download(id=FILE_ID, output=path, quiet=False)
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    bundle["model"].eval()
    return bundle


def predict(text, bundle):
    tok, model = bundle["tokenizer"], bundle["model"]
    inputs = tok(text, return_tensors="pt", truncation=True,
                 max_length=bundle.get("max_length", 256))
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=1)[0]
    label_id = int(probs.argmax())
    return bundle["id2label"][label_id], float(probs[label_id]), probs.tolist()


try:
    bundle = load_bundle(MODEL_PATH)
except Exception as e:
    st.error(f"Could not load the model: {e}")
    st.stop()

# ---------------------------------------------------------------- session state
st.session_state.setdefault("title", "")
st.session_state.setdefault("body", "")
st.session_state.setdefault("history", [])


def load_example(key):
    st.session_state.title, st.session_state.body = EXAMPLES[key]


def clear_all():
    st.session_state.title = ""
    st.session_state.body = ""

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("ℹ️ About")
    st.write(
        "This app uses **BERT** (`bert-base-uncased`) fine-tuned on the "
        "**WELFake** dataset to classify news as *fake* or *real*."
    )
    st.markdown("**How to use**")
    st.markdown("1. Paste a headline and article\n2. Click **Analyze**\n3. Read the result and confidence")
    st.divider()
    st.warning(
        "The model spots writing patterns from its training data. "
        "It does **not** fact-check claims. Use it as a guide, not proof."
    )
    if st.session_state.history:
        st.divider()
        st.subheader("🕘 Recent checks")
        for item in reversed(st.session_state.history[-5:]):
            icon = "🔴" if item["label"] == "FAKE" else "🟢"
            st.caption(f"{icon} {item['label']} ({item['conf']:.0%}) · {item['snippet']}")
        if st.button("Clear history"):
            st.session_state.history = []
            st.rerun()

# ---------------------------------------------------------------- header
st.markdown(
    """
    <div class="hero">
        <h1>📰 Fake News Detector</h1>
        <p>Paste a news story and let AI tell you if it looks real or fake</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- inputs
st.markdown("##### ✨ Try an example")
c1, c2, c3 = st.columns(3)
for col, key in zip((c1, c2), EXAMPLES):
    col.button(key, on_click=load_example, args=(key,), use_container_width=True)
c3.button("🗑️ Clear", on_click=clear_all, use_container_width=True)

st.text_input("Headline (optional)", key="title", placeholder="e.g. Government announces new policy")
st.text_area("Article text", key="body", height=220,
             placeholder="Paste the full news article here...")

word_count = len(st.session_state.body.split())
st.caption(f"📝 {word_count} words" + ("  ·  ⚠️ Longer than ~200 words will be truncated by the model" if word_count > 200 else ""))

analyze = st.button("🔍 Analyze", type="primary", use_container_width=True)

# ---------------------------------------------------------------- result
if analyze:
    title, body = st.session_state.title.strip(), st.session_state.body.strip()
    text = f"{title} [SEP] {body}" if title else body

    if len(body.split()) < 5 and not title:
        st.warning("Please enter some text first (at least a few words).")
    else:
        with st.spinner("Analyzing the article..."):
            label, conf, probs = predict(text, bundle)

        st.session_state.history.append(
            {"label": label, "conf": conf, "snippet": (title or body)[:35] + "..."}
        )

        css = "fake" if label == "FAKE" else "real"
        icon = "🚨" if label == "FAKE" else "✅"
        msg = ("This article shows patterns typical of fake news."
               if label == "FAKE" else "This article looks like genuine reporting.")
        st.markdown(
            f"""
            <div class="result {css}">
                <p class="big">{icon} {label}</p>
                <p class="sub">{msg}</p>
                <p class="sub"><b>Confidence: {conf:.1%}</b></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if conf < 0.70:
            st.info("🤔 The model is not very sure about this one. Double-check with trusted sources.")

        st.markdown("##### 📊 Probability breakdown")
        for i, p in enumerate(probs):
            name = bundle["id2label"][i]
            st.progress(p, text=f"{'🔴' if name == 'FAKE' else '🟢'} {name}: {p:.1%}")

        with st.expander("💡 Tips to verify news yourself"):
            st.markdown(
                "- Check if trusted outlets report the same story\n"
                "- Look for the original source and the date\n"
                "- Be careful with shocking headlines and ALL CAPS\n"
                "- Use fact-checking sites like Snopes or Alt News"
            )

st.markdown('<div class="footer">Built with BERT · Hugging Face · Streamlit</div>', unsafe_allow_html=True)