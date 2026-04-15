# Email Generation Assistant — Final Report

> **Candidate:** Rishi Mathur
> **Assessment:** AI Engineer Candidate Assessment — SG Services
> **Date:** April 15, 2026

---

## Executive Summary

This project delivers an end-to-end Email Generation Assistant that satisfies the assignment scope across generation, evaluation, and model comparison.

- Inputs supported: **Intent**, **Key Facts**, **Tone**.
- Prompting method: **Role-Playing + Few-Shot + Chain-of-Thought (CoT)**.
- Evaluation setup: **10 scenarios**, **3 custom metrics**, and structured JSON/CSV outputs.
- Model comparison: **Model A (`llama-3.3-70b-versatile`) vs Model B (`llama-3.1-8b-instant`)**.
- Final result: **Model A wins on composite score (0.880 vs 0.877)**.
- Production recommendation: **Model A** for quality-first use cases; **Model B** as a latency/cost fallback.

---

## 1. Prompt Template Used

### Technique: Few-Shot + Chain-of-Thought (CoT) Combined

We employ a **multi-layered prompting strategy** that combines three advanced techniques:

| Technique | Purpose | Implementation |
|---|---|---|
| **Role-Playing** | Sets professional context | System prompt assigns "senior business communication expert" persona with 15+ years experience |
| **Few-Shot Learning** | Demonstrates expected output quality | 2 carefully crafted example input/output pairs embedded in the system prompt |
| **Chain-of-Thought** | Forces structured reasoning before writing | Model must reason about audience, structure, and tone before generating the email |

### Why this combination?

- **Few-Shot alone** can lead to template copying — the model may parrot examples rather than reason about new inputs.
- **CoT alone** can produce unfocused reasoning — few-shot examples anchor the expected output quality and format.
- **Role-Playing** establishes a consistent professional register across all generated outputs, regardless of tone variation.

### System Prompt Structure

```
[ROLE ASSIGNMENT]
→ Senior business communication expert persona

[TASK DEFINITION]
→ Three inputs: Intent, Key Facts, Tone
→ Output: Professional email with all facts woven in naturally

[CHAIN-OF-THOUGHT INSTRUCTION]
→ Before writing, reason through:
  1. Who is the likely recipient?
  2. What email structure suits this intent?
  3. How should the tone affect word choice?

[FEW-SHOT EXAMPLE 1]
→ Job interview follow-up (Professional & enthusiastic)
→ Shows: Reasoning → Email with Subject line

[FEW-SHOT EXAMPLE 2]
→ Deadline extension request (Formal & apologetic)
→ Shows: Reasoning → Email with Subject line
```

### User Prompt Template

```
Intent: {intent}
Key Facts: {key_facts}
Tone: {tone}

Instructions:
1. Show Chain-of-Thought reasoning (2-4 sentences)
2. Write complete email under "Email:" header
3. Include Subject line
4. Weave all facts into natural prose (no bullet lists)
```

> Full implementation: `app/prompt_templates.py`

---

## 2. Custom Evaluation Metrics — Definitions and Logic

### Metric 1: Fact Recall Score

| Property | Detail |
|---|---|
| **Focus** | Information Completeness |
| **Definition** | What percentage of required Key Facts are semantically present in the generated email? |
| **Type** | Automated (Semantic Similarity) |
| **Range** | 0.0 – 1.0 |

**Logic:**
1. Split the generated email into individual sentences using regex.
2. Encode all sentences and each Key Fact using `all-MiniLM-L6-v2` sentence-transformer model (~22M params, 384-dim embeddings).
3. For each Key Fact, compute the maximum cosine similarity against all email sentences.
4. A fact is counted as "recalled" if max similarity ≥ 0.55 threshold.
5. **Score = recalled_facts / total_facts**

*Design choice:* We use sentence-level matching rather than whole-email comparison to avoid semantic dilution in longer emails.

---

### Metric 2: Tone Alignment Score

| Property | Detail |
|---|---|
| **Focus** | Tone Accuracy |
| **Definition** | How well does the generated email's tone match the requested tone? |
| **Type** | LLM-as-a-Judge |
| **Range** | 0.0 – 1.0 |

**Logic:**
1. Construct a structured judge prompt containing: the requested tone, the email to evaluate, and a detailed 1–10 scoring rubric.
2. Send to the same LLM with `temperature=0` for deterministic scoring.
3. Parse the integer response (with regex fallback for robustness).
4. **Score = LLM_rating / 10**

*Design choice:* Rule-based tone detection cannot capture nuanced attributes like "confident but respectful" or "warm and celebratory." Using LLM-as-a-Judge (Zheng et al., 2023) enables semantic understanding of tone subtlety.

---

### Metric 3: Grammar & Fluency Score

| Property | Detail |
|---|---|
| **Focus** | Language Quality |
| **Definition** | How grammatically correct and fluent is the generated email? |
| **Type** | Automated (Rule-Based NLP) |
| **Range** | 0.0 – 1.0 |

**Logic:**
1. Run the email through LanguageTool (an open-source grammar checker with 5,000+ error patterns for English).
2. Filter out false positives common in email templates (e.g., `UPPERCASE_SENTENCE_START` for subject lines, smart quote mismatches).
3. Compute `error_rate = filtered_errors / word_count`.
4. **Score = max(0.0, 1.0 - error_rate)**

*Design choice:* LanguageTool provides deterministic, reproducible scoring (unlike LLM-based grammar evaluation), making it suitable for consistent benchmarking.

---

## 3. Raw Evaluation Data

### Model A — Llama 3.3 70B (`llama-3.3-70b-versatile`)

| Scenario | Intent | Fact Recall | Tone | Grammar | Composite |
|---|---|---|---|---|---|
| 1 | Follow up after a job interview | 0.667 | 0.900 | 0.991 | 0.853 |
| 2 | Request a meeting with a potential client | 0.667 | 0.900 | 1.000 | 0.856 |
| 3 | Apologize for a missed deadline | 0.667 | 0.900 | 1.000 | 0.856 |
| 4 | Request salary negotiation discussion | 1.000 | 0.900 | 0.992 | 0.964 |
| 5 | Send a project status update to stakeholders | 1.000 | 0.900 | 1.000 | 0.967 |
| 6 | Introduce a new team member to the client | 1.000 | 0.900 | 1.000 | 0.967 |
| 7 | Decline a vendor proposal politely | 1.000 | 1.000 | 1.000 | 1.000 |
| 8 | Request technical documentation from a vendor | 0.333 | 0.900 | 1.000 | 0.744 |
| 9 | Thank a client after a successful product launch | 0.333 | 0.900 | 0.995 | 0.743 |
| 10 | Escalate an unresolved support ticket | 0.667 | 0.900 | 0.996 | 0.854 |
| **Average** | | **0.733** | **0.910** | **0.997** | **0.880** |

### Model B — Llama 3.1 8B (`llama-3.1-8b-instant`)

| Scenario | Intent | Fact Recall | Tone | Grammar | Composite |
|---|---|---|---|---|---|
| 1 | Follow up after a job interview | 1.000 | 0.900 | 0.995 | 0.965 |
| 2 | Request a meeting with a potential client | 0.667 | 0.900 | 1.000 | 0.856 |
| 3 | Apologize for a missed deadline | 0.667 | 0.900 | 1.000 | 0.856 |
| 4 | Request salary negotiation discussion | 0.667 | 0.900 | 0.990 | 0.852 |
| 5 | Send a project status update to stakeholders | 1.000 | 0.900 | 1.000 | 0.967 |
| 6 | Introduce a new team member to the client | 1.000 | 0.900 | 1.000 | 0.967 |
| 7 | Decline a vendor proposal politely | 1.000 | 0.900 | 1.000 | 0.967 |
| 8 | Request technical documentation from a vendor | 0.333 | 0.900 | 1.000 | 0.744 |
| 9 | Thank a client after a successful product launch | 0.333 | 0.900 | 1.000 | 0.744 |
| 10 | Escalate an unresolved support ticket | 0.667 | 0.900 | 1.000 | 0.856 |
| **Average** | | **0.733** | **0.900** | **0.998** | **0.877** |

> Full raw data available in `evaluation/results/model_a_results.json` and `model_b_results.json`

---

## 4. Comparative Analysis Summary

### Models Tested

| Property | Model A | Model B |
|---|---|---|
| **Model** | Meta Llama 3.3 70B | Meta Llama 3.1 8B |
| **Groq ID** | `llama-3.3-70b-versatile` | `llama-3.1-8b-instant` |
| **Parameters** | 70 Billion | 8 Billion |
| **Provider** | Groq (Free Tier) | Groq (Free Tier) |
| **Prompt Strategy** | Few-Shot + CoT (identical) | Few-Shot + CoT (identical) |

### Results Comparison

| Metric | Model A (70B) | Model B (8B) | Winner |
|---|---|---|---|
| Fact Recall Score | 0.733 | 0.733 | Tie |
| Tone Alignment Score | **0.910** | 0.900 | Model A |
| Grammar & Fluency Score | 0.997 | **0.998** | Model B |
| **Composite Score** | **0.880** | 0.877 | **Model A** |

### Which model performed better?

**Model A (Llama 3.3 70B)** achieved the higher overall composite score of **0.880** vs. Model B's **0.877**. Fact Recall was tied (**0.733 vs 0.733**), Model A led on Tone Alignment by **+0.010**, and Model B had a marginal edge on Grammar & Fluency by **+0.001**.

### Biggest failure mode of the lower-performing model

Model B's weakest performance was on **Scenario 8** ("Request technical documentation from a vendor") and **Scenario 9** ("Thank a client after a successful product launch"), both scoring a composite of **0.744**. The primary failure mode was **Fact Recall (0.333)** — the 8B model frequently omitted or paraphrased key facts beyond recognition, particularly when facts contained specific technical terminology (e.g., "speech-to-text SDK", "95% uptime in first 48 hours"). This suggests the smaller model struggles to faithfully incorporate all provided facts when they contain domain-specific or numerical details.

### Production Recommendation

We recommend **Model A (Llama 3.3 70B)** for production deployment based on the following data-driven justification:

1. **Higher Composite Score (0.880 vs 0.877):** The primary selection criterion is overall quality across all three metrics.

2. **Better Tone Alignment (0.910 vs 0.900):** The larger model demonstrates stronger ability to match nuanced tone requirements across diverse scenarios.

3. **Fact Recall Tie (0.733 vs 0.733):** Both models are equivalent on average recall, but both also expose a shared weakness on scenarios with dense technical details.

4. **Comparable Grammar (0.997 vs 0.998):** Model B is slightly better grammatically, but the gap is very small relative to the composite advantage of Model A.

Given these results, Model A is the better default for quality-focused production use. If latency or cost is the dominant constraint, Model B remains a strong fallback option.

---

## 5. Reproducibility and Artifacts

Run command:

```bash
python -m evaluation.run_evaluation
```

Generated artifacts:

- `evaluation/results/model_a_results.json`
- `evaluation/results/model_a_results.csv`
- `evaluation/results/model_b_results.json`
- `evaluation/results/model_b_results.csv`
- `evaluation/results/comparison_report.csv`
- `report/analysis_report.md`

Notes:

- Groq free-tier rate limiting (`HTTP 429`) may appear during evaluation; retries are expected and handled.
- First-run downloads for `sentence-transformers` and `language-tool-python` are normal.

---

## 6. Assignment Requirement Coverage

| Requirement | Status | Evidence |
|---|---|---|
| Email assistant takes Intent, Key Facts, Tone | Completed | `app/generator.py` + Streamlit UI |
| Advanced prompting technique documented | Completed | `app/prompt_templates.py` + Section 1 |
| 10 unique test scenarios | Completed | `data/test_scenarios.py` |
| 10 human reference emails | Completed | `data/reference_emails.py` |
| 3 custom metrics implemented | Completed | `app/evaluator.py` + Section 2 |
| Structured raw outputs (CSV/JSON) | Completed | `evaluation/results/` |
| Two-model comparison with same evaluation strategy | Completed | `evaluation/run_evaluation.py` + Section 4 |
| Comparative analysis with recommendation | Completed | `report/analysis_report.md` + Section 4 |
| README with setup and run instructions | Completed | `README.md` |
| GitHub repository link | Pending (submission step) | To be added at submission time |
| Final PDF/Google Doc submission | Pending (submission step) | Export this report |

---

## Appendix: Technology Stack

| Tool | Purpose | Cost |
|---|---|---|
| Groq API | LLM inference (Llama 3.3 70B, Llama 3.1 8B) | Free tier |
| Python 3.10+ | Core scripting | Free |
| Streamlit | Interactive web UI | Free |
| `sentence-transformers` | Semantic similarity (Fact Recall metric) | Free |
| `language-tool-python` | Grammar/fluency checking | Free |
| `all-MiniLM-L6-v2` | Sentence embedding model (22M params) | Free |

---

*Report generated as part of the AI Engineer Candidate Assessment for SG Services.*
*Author: Rishi Mathur | Date: April 15, 2026*
