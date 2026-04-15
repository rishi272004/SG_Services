"""
Email Generation Assistant — Streamlit UI
==========================================

Interactive web interface for generating professional emails using
Groq-hosted LLMs with advanced prompt engineering (Few-Shot + CoT).

Run with:
    streamlit run ui/streamlit_app.py
"""

import sys
from pathlib import Path

# Ensure the project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

from app.generator import generate_email

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Email Generation Assistant",
    page_icon="📧",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .stApp {
        max-width: 900px;
        margin: 0 auto;
    }
    .main-header {
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .email-output {
        background: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 1.5rem;
        font-family: 'Georgia', serif;
        line-height: 1.6;
        white-space: pre-wrap;
    }
    .reasoning-box {
        background: #e8f4f8;
        border-left: 4px solid #1e88e5;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("# 📧 Email Generation Assistant")
st.markdown(
    "*AI-powered professional email generation using advanced prompt engineering "
    "(Few-Shot + Chain-of-Thought) — Powered by Groq*"
)
st.divider()

# ---------------------------------------------------------------------------
# Sidebar — Configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")

    model_choice = st.selectbox(
        "LLM Model",
        options=["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
        index=0,
        help="Select the model to use for generation. Both are free via Groq.",
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.1,
        help="Higher = more creative, lower = more deterministic.",
    )

    st.divider()
    st.markdown("### 📊 About the Metrics")
    st.markdown("""
    The evaluation system uses 3 custom metrics:

    1. **Fact Recall** — Semantic similarity check that all key facts appear in the email.
    2. **Tone Alignment** — LLM-as-a-Judge rates tone match (1–10 scale).
    3. **Grammar & Fluency** — LanguageTool error count normalized by word count.
    """)

    st.divider()
    st.markdown(
        "Built for **SG Services AI Engineer Assessment**  \n"
        "By Rishi Mathur"
    )

# ---------------------------------------------------------------------------
# Main Input Form
# ---------------------------------------------------------------------------
col1, col2 = st.columns([2, 1])

with col1:
    intent = st.text_input(
        "📌 Email Intent",
        placeholder="e.g., Follow up after a job interview",
        help="The core purpose of the email.",
    )

with col2:
    tone = st.selectbox(
        "🎭 Tone",
        options=[
            "Professional and enthusiastic",
            "Formal and persuasive",
            "Apologetic and professional",
            "Confident but respectful",
            "Formal and reassuring",
            "Warm and professional",
            "Polite and diplomatic",
            "Formal and urgent",
            "Warm and celebratory",
            "Firm but professional",
            "Casual and friendly",
        ],
        help="The desired emotional register of the email.",
    )

facts_raw = st.text_area(
    "📋 Key Facts (one per line)",
    placeholder="- Meeting was on Monday with the VP of Engineering\n"
                "- Discussed the Q3 product roadmap\n"
                "- Action item: send proposal by Friday",
    height=120,
    help="Each fact will be seamlessly woven into the email body.",
)

# ---------------------------------------------------------------------------
# Generate Button
# ---------------------------------------------------------------------------
if st.button("✉️ Generate Email", type="primary", use_container_width=True):
    if not intent:
        st.warning("Please enter an email intent.")
    elif not facts_raw.strip():
        st.warning("Please enter at least one key fact.")
    else:
        # Parse key facts from newline-separated input
        key_facts = [
            line.strip().lstrip("-•*").strip()
            for line in facts_raw.strip().split("\n")
            if line.strip()
        ]

        with st.spinner(f"Generating with `{model_choice}`..."):
            try:
                result = generate_email(
                    intent=intent,
                    key_facts=key_facts,
                    tone=tone,
                    model=model_choice,
                    temperature=temperature,
                )

                # ---- Display Chain-of-Thought Reasoning ----
                if result["reasoning"]:
                    st.markdown("### 🧠 Chain-of-Thought Reasoning")
                    st.markdown(
                        f'<div class="reasoning-box">{result["reasoning"]}</div>',
                        unsafe_allow_html=True,
                    )

                # ---- Display Generated Email ----
                st.markdown("### ✉️ Generated Email")
                st.markdown(
                    f'<div class="email-output">{result["email"]}</div>',
                    unsafe_allow_html=True,
                )

                # ---- Metadata ----
                with st.expander("🔍 Generation Details"):
                    st.json({
                        "model": result["model"],
                        "temperature": temperature,
                        "intent": intent,
                        "tone": tone,
                        "key_facts": key_facts,
                    })

                # ---- Copy button ----
                st.code(result["email"], language=None)
                st.success("✅ Email generated successfully!")

            except EnvironmentError as e:
                st.error(f"⚠️ Configuration Error: {e}")
            except Exception as e:
                st.error(f"❌ Generation failed: {e}")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
st.markdown(
    "<div style='text-align: center; color: #888; font-size: 0.85rem;'>"
    "Email Generation Assistant — Advanced Prompt Engineering (Few-Shot + CoT) "
    "| Powered by Groq Free Tier"
    "</div>",
    unsafe_allow_html=True,
)
