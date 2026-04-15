# 📧 Email Generation Assistant

> **AI Engineer Candidate Assessment — SG Services**
>
> A production-quality email generation system using advanced prompt engineering,
> custom evaluation metrics, and multi-model comparison.

---

## 🎯 Project Overview

This project implements an AI-powered Email Generation Assistant that:

1. **Generates professional emails** from three inputs — Intent, Key Facts, and Tone
2. **Uses advanced prompt engineering** — combining Few-Shot Learning + Chain-of-Thought (CoT) reasoning
3. **Evaluates output quality** using 3 custom-designed metrics across 10 test scenarios
4. **Compares two LLM models** (Llama 3.3 70B vs. Llama 3.1 8B) with quantitative analysis

All inference runs on **Groq's free tier** — no paid API keys required.

---

## 🏗️ Architecture

```
email-generation-assistant/
│
├── app/                          # Core application logic
│   ├── __init__.py
│   ├── prompt_templates.py       # Few-Shot + CoT prompt templates
│   ├── generator.py              # Email generation via Groq API
│   └── evaluator.py              # 3 custom evaluation metrics
│
├── data/                         # Test data
│   ├── test_scenarios.py         # 10 unique input scenarios
│   └── reference_emails.py       # 10 human-written reference emails
│
├── evaluation/                   # Evaluation pipeline
│   ├── run_evaluation.py         # Main evaluation runner
│   └── results/                  # Auto-generated output
│       ├── model_a_results.json
│       ├── model_b_results.json
│       └── comparison_report.csv
│
├── ui/                           # Interactive UI
│   └── streamlit_app.py          # Streamlit web interface
│
├── report/                       # Analysis
│   └── analysis_report.md        # Auto-generated comparison report
│
├── .env.example                  # API key template
├── .gitignore
├── requirements.txt
└── README.md                     # ← You are here
```

---

## 🚀 Setup & Installation

### Prerequisites

- **Python 3.10+**
- **Java 8+** (required by `language-tool-python` for grammar checking)
- **Free Groq API key** from [console.groq.com](https://console.groq.com)

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/email-generation-assistant.git
cd email-generation-assistant
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure API Key

```bash
# Copy the example env file
cp .env.example .env

# Edit .env and add your Groq API key
# GROQ_API_KEY=gsk_your_actual_key_here
```

> Get your free API key at [https://console.groq.com](https://console.groq.com)

---

## 📖 How to Run

### 1. Interactive Email Generation (Streamlit UI)

```bash
streamlit run ui/streamlit_app.py
```

This launches a web UI where you can:
- Enter an email intent, key facts, and tone
- Choose between Llama 3.3 70B and Llama 3.1 8B models
- See Chain-of-Thought reasoning and the generated email
- Adjust temperature for creativity control

### 2. Run the Full Evaluation Pipeline

```bash
python -m evaluation.run_evaluation
```

This will:
- Generate emails for all 10 test scenarios using **both models**
- Score each email on all 3 custom metrics
- Save results to `evaluation/results/` (JSON + CSV)
- Auto-generate the comparison report at `report/analysis_report.md`

> ⚠️ The evaluation takes ~5–10 minutes due to rate limiting on Groq's free tier.

---

## 🧠 Prompt Engineering Technique

### Combined Few-Shot + Chain-of-Thought (CoT)

We use a **multi-layered prompting strategy** that combines three advanced techniques:

| Technique | Purpose | Implementation |
|---|---|---|
| **Role-Playing** | Sets professional context | System prompt assigns "senior business communication expert" persona |
| **Few-Shot Learning** | Demonstrates expected output quality | 2 example input/output pairs in system prompt |
| **Chain-of-Thought** | Forces structured reasoning before writing | Model must reason about audience, structure, and tone before generating |

**Why this combination?**
- Few-Shot alone → templates get copied verbatim; CoT forces genuine reasoning
- CoT alone → reasoning can wander; few-shot examples anchor output quality
- Role-playing → consistent professional register across all outputs

> See [`app/prompt_templates.py`](app/prompt_templates.py) for the full prompt.

---

## 📊 Custom Evaluation Metrics

### Metric 1: Fact Recall Score
| Property | Detail |
|---|---|
| **Focus** | Information completeness |
| **Definition** | What percentage of required Key Facts appear in the generated email? |
| **Logic** | For each fact, compute max cosine similarity (via `all-MiniLM-L6-v2`) against every sentence in the email. A fact is "recalled" if similarity ≥ 0.55. Score = recalled / total. |
| **Range** | 0.0 – 1.0 |
| **Type** | Automated (Semantic Similarity) |

### Metric 2: Tone Alignment Score
| Property | Detail |
|---|---|
| **Focus** | Tone accuracy |
| **Definition** | How well does the email's tone match the requested tone? |
| **Logic** | Uses **LLM-as-a-Judge**: sends the email + requested tone to the LLM with a 1–10 rubric. Score = LLM rating / 10. |
| **Range** | 0.0 – 1.0 |
| **Type** | LLM-as-a-Judge |

### Metric 3: Grammar & Fluency Score
| Property | Detail |
|---|---|
| **Focus** | Language quality |
| **Definition** | How grammatically correct and fluent is the email? |
| **Logic** | Uses `language-tool-python` to count grammar/spelling errors, filtering email-specific false positives. Score = 1 - (errors / word_count), clamped to [0, 1]. |
| **Range** | 0.0 – 1.0 |
| **Type** | Automated (Rule-Based NLP) |

> See [`app/evaluator.py`](app/evaluator.py) for the full implementation.

---

## 🔬 Model Comparison

| Property | Model A | Model B |
|---|---|---|
| **Model** | Meta Llama 3.3 70B | Meta Llama 3.1 8B |
| **Groq ID** | `llama-3.3-70b-versatile` | `llama-3.1-8b-instant` |
| **Architecture** | Dense Transformer (70B) | Dense Transformer (8B) |
| **Prompt** | Identical (Few-Shot + CoT) | Identical (Few-Shot + CoT) |

Both models are evaluated on the exact same 10 scenarios using the same 3 metrics.
The comparison isolates **model capability** as the only variable.

> See [`report/analysis_report.md`](report/analysis_report.md) for full results after running the evaluation.

---

## 📁 Output Files

After running the evaluation, you'll find:

| File | Description |
|---|---|
| `evaluation/results/model_a_results.json` | Full results for Llama 3.3 70B |
| `evaluation/results/model_b_results.json` | Full results for Llama 3.1 8B |
| `evaluation/results/model_a_results.csv` | CSV summary for Model A |
| `evaluation/results/model_b_results.csv` | CSV summary for Model B |
| `evaluation/results/comparison_report.csv` | Side-by-side comparison |
| `report/analysis_report.md` | Written analysis with recommendation |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| **Groq API** | LLM inference (free tier) |
| **Streamlit** | Interactive web UI |
| **sentence-transformers** | Semantic similarity for Fact Recall metric |
| **language-tool-python** | Grammar/fluency checking |
| **python-dotenv** | Environment variable management |
| **pandas** | Data manipulation |

---

## 👤 Author

**Rishi Mathur** — AI Engineer Candidate Assessment for SG Services

---

## 📝 License

This project is created as part of an interview assessment.
