# Model Comparison Analysis

> Generated on 2026-04-15 11:54:40

## Models Tested

| Property | Model A | Model B |
|---|---|---|
| **Model ID** | `llama-3.3-70b-versatile` | `llama-3.1-8b-instant` |
| **Provider** | Meta (via Groq) | Meta (via Groq) |
| **Parameters** | 70B | 8B |
| **Prompt Strategy** | Few-Shot + Chain-of-Thought | Few-Shot + Chain-of-Thought |

> Both models were tested with **identical prompts** (same system prompt with
> Few-Shot examples and Chain-of-Thought reasoning) to isolate model capability
> as the only variable.

## Metric Definitions & Logic

1. **Fact Recall Score**: Measures how many required key facts are captured in the generated email using sentence-level semantic similarity.
2. **Tone Alignment Score**: Uses LLM-as-a-Judge to rate tone match on a 1-10 scale, then normalizes to 0.0-1.0.
3. **Grammar & Fluency Score**: Uses LanguageTool error counts normalized by word count and computes `1 - error_rate`.

## Results Summary

| Metric | Model A Avg | Model B Avg | Winner |
|---|---|---|---|
| Fact Recall Score | 0.733 | 0.733 | Tie |
| Tone Alignment Score | 0.910 | 0.900 | Model A |
| Grammar & Fluency Score | 0.997 | 0.998 | Model B |
| Composite Score | 0.880 | 0.877 | Model A |

## Key Findings

### Which model performed better?

**Model A (llama-3.3-70b)** achieved the higher composite score across all 10 test scenarios.

### Biggest failure mode of the lower-performing model

The lowest-scoring scenario for the weaker model was **Scenario 8**
("Request technical documentation from a vendor") with a composite score of **0.744**.

- Fact Recall: 0.333
- Tone Alignment: 0.900
- Grammar & Fluency: 1.000

### Production Recommendation

Based on the quantitative evaluation across all three custom metrics, we
recommend **Model A (llama-3.3-70b)** for production deployment because it
achieved the highest composite score (**0.880 vs 0.877**). Metric breakdown:
Fact Recall **0.733 vs 0.733** (tie), Tone Alignment **0.910 vs 0.900** (Model A),
Grammar & Fluency **0.997 vs 0.998** (Model B).
