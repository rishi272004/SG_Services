"""
Evaluation Runner
=================

Runs the full evaluation pipeline:
1. Generates emails for all 10 test scenarios using two different models.
2. Scores each email on three custom metrics.
3. Outputs structured results as JSON and CSV.
4. Generates a comparison report.

Usage (from project root):
    python -m evaluation.run_evaluation

Models Tested:
    Model A — llama-3.3-70b-versatile  (Meta Llama 3.3, 70B params)
    Model B — llama-3.1-8b-instant     (Meta Llama 3.1, 8B params)
"""

import json
import csv
import os
import sys
import time
import logging
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------------
# Ensure the project root is on the Python path
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from groq import Groq
from dotenv import load_dotenv

from app.generator import generate_email
from app.evaluator import fact_recall_score, tone_alignment_score, grammar_fluency_score
from data.test_scenarios import TEST_SCENARIOS

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
load_dotenv(PROJECT_ROOT / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

MODELS = {
    "model_a": "llama-3.3-70b-versatile",
    "model_b": "llama-3.1-8b-instant",
}

RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"

# Rate-limit delay between API calls (seconds) to stay within Groq free tier
API_DELAY = 3


def run_evaluation(
    model_key: str,
    model_name: str,
    client: Groq,
) -> tuple[list[dict], float]:
    """
    Run all 10 scenarios through a given model and score each output.

    Parameters
    ----------
    model_key : str
        Identifier for file naming (e.g., "model_a").
    model_name : str
        Groq model ID (e.g., "llama-3.3-70b-versatile").
    client : Groq
        Initialized Groq client.

    Returns
    -------
    tuple[list[dict], float]
        (results_list, average_composite_score)
    """
    results = []

    for scenario in TEST_SCENARIOS:
        sid = scenario["id"]
        logger.info("━━━ Scenario %d/10 | Model: %s ━━━", sid, model_name)
        logger.info("Intent: %s", scenario["intent"])

        # --- Generate email ---------------------------------------------------
        try:
            output = generate_email(
                intent=scenario["intent"],
                key_facts=scenario["key_facts"],
                tone=scenario["tone"],
                model=model_name,
                client=client,
            )
            email = output["email"]
            reasoning = output["reasoning"]
        except Exception as e:
            logger.error("Generation failed for scenario %d: %s", sid, e)
            email = ""
            reasoning = ""

        time.sleep(API_DELAY)  # Rate-limit between generation and judge call

        # --- Metric 1: Fact Recall -------------------------------------------
        metric1 = fact_recall_score(email, scenario["key_facts"])

        # --- Metric 2: Tone Alignment (LLM-as-Judge) ------------------------
        metric2 = tone_alignment_score(email, scenario["tone"], client, model_name)
        time.sleep(API_DELAY)

        # --- Metric 3: Grammar & Fluency ------------------------------------
        metric3 = grammar_fluency_score(email)

        # --- Composite -------------------------------------------------------
        composite = round((metric1 + metric2 + metric3) / 3, 3)

        results.append({
            "scenario_id": sid,
            "intent": scenario["intent"],
            "tone": scenario["tone"],
            "generated_email": email,
            "reasoning": reasoning,
            "fact_recall_score": metric1,
            "tone_alignment_score": metric2,
            "grammar_fluency_score": metric3,
            "composite_score": composite,
        })

        logger.info(
            "Scores → Fact Recall: %.3f | Tone: %.3f | Grammar: %.3f | Composite: %.3f",
            metric1, metric2, metric3, composite,
        )

    # ---- Persist results -----------------------------------------------------
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    json_path = RESULTS_DIR / f"{model_key}_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info("Saved JSON → %s", json_path)

    csv_path = RESULTS_DIR / f"{model_key}_results.csv"
    fieldnames = [
        "scenario_id", "intent", "tone",
        "fact_recall_score", "tone_alignment_score",
        "grammar_fluency_score", "composite_score",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in fieldnames})
    logger.info("Saved CSV  → %s", csv_path)

    avg = round(sum(r["composite_score"] for r in results) / len(results), 3)
    return results, avg


def generate_comparison_report(
    results_a: list[dict],
    avg_a: float,
    results_b: list[dict],
    avg_b: float,
) -> None:
    """Generate a CSV comparison report and a markdown summary."""

    # --- CSV comparison ---
    comparison_path = RESULTS_DIR / "comparison_report.csv"
    with open(comparison_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "scenario_id", "intent",
            "model_a_fact_recall", "model_a_tone", "model_a_grammar", "model_a_composite",
            "model_b_fact_recall", "model_b_tone", "model_b_grammar", "model_b_composite",
        ])
        for ra, rb in zip(results_a, results_b):
            writer.writerow([
                ra["scenario_id"], ra["intent"],
                ra["fact_recall_score"], ra["tone_alignment_score"],
                ra["grammar_fluency_score"], ra["composite_score"],
                rb["fact_recall_score"], rb["tone_alignment_score"],
                rb["grammar_fluency_score"], rb["composite_score"],
            ])
    logger.info("Saved comparison CSV → %s", comparison_path)

    # --- Compute per-metric averages ---
    def avg_metric(results, key):
        return round(sum(r[key] for r in results) / len(results), 3)

    metrics_summary = {
        "Fact Recall Score": (
            avg_metric(results_a, "fact_recall_score"),
            avg_metric(results_b, "fact_recall_score"),
        ),
        "Tone Alignment Score": (
            avg_metric(results_a, "tone_alignment_score"),
            avg_metric(results_b, "tone_alignment_score"),
        ),
        "Grammar & Fluency Score": (
            avg_metric(results_a, "grammar_fluency_score"),
            avg_metric(results_b, "grammar_fluency_score"),
        ),
        "Composite Score": (avg_a, avg_b),
    }

    fact_a, fact_b = metrics_summary["Fact Recall Score"]
    tone_a, tone_b = metrics_summary["Tone Alignment Score"]
    grammar_a, grammar_b = metrics_summary["Grammar & Fluency Score"]

    if avg_a > avg_b:
        winner = "Model A (llama-3.3-70b)"
        weaker_model = "Model B (llama-3.1-8b)"
        loser_results = results_b
    elif avg_b > avg_a:
        winner = "Model B (llama-3.1-8b)"
        weaker_model = "Model A (llama-3.3-70b)"
        loser_results = results_a
    else:
        winner = "Tie"
        weaker_model = "Neither model (tie on composite score)"
        loser_results = []

    # --- Find worst scenario for the loser ---
    if loser_results:
        worst = min(loser_results, key=lambda r: r["composite_score"])
    else:
        combined = [
            {"model": "Model A", **r} for r in results_a
        ] + [
            {"model": "Model B", **r} for r in results_b
        ]
        worst = min(combined, key=lambda r: r["composite_score"])

    if winner == "Tie":
        better_text = (
            "Both models achieved the same composite score across all 10 scenarios."
        )
        failure_heading = "### Biggest failure mode observed"
        failure_intro = (
            "The lowest-scoring scenario across both models was "
            f"**Scenario {worst['scenario_id']}** (\"{worst['intent']}\") "
            f"with a composite score of **{worst['composite_score']:.3f}**."
        )
        recommendation_text = (
            "With equal composite performance, choose based on deployment needs: "
            "use the larger model for quality-sensitive use cases and the smaller "
            "model for latency/cost-sensitive use cases."
        )
    else:
        better_text = (
            f"**{winner}** achieved the higher composite score across all 10 test scenarios."
        )
        failure_heading = "### Biggest failure mode of the lower-performing model"
        failure_intro = (
            f"The lowest-scoring scenario for the weaker model (**{weaker_model}**) was "
            f"**Scenario {worst['scenario_id']}** (\"{worst['intent']}\") with a "
            f"composite score of **{worst['composite_score']:.3f}**."
        )
        recommendation_text = (
            f"Based on the quantitative evaluation across all three custom metrics, "
            f"we recommend **{winner}** for production deployment because it achieved "
            f"the highest composite score (**{max(avg_a, avg_b):.3f} vs {min(avg_a, avg_b):.3f}**). "
            f"Metric breakdown: Fact Recall **{fact_a:.3f} vs {fact_b:.3f}**, "
            f"Tone Alignment **{tone_a:.3f} vs {tone_b:.3f}**, Grammar & Fluency "
            f"**{grammar_a:.3f} vs {grammar_b:.3f}**."
        )

    # --- Write analysis report ---
    report_dir = PROJECT_ROOT / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "analysis_report.md"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"""# Model Comparison Analysis

> Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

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

1. **Fact Recall Score**: Measures how many required key facts are captured in the generated email using sentence-level semantic similarity. A fact is counted as recalled if cosine similarity exceeds the threshold.
2. **Tone Alignment Score**: Uses LLM-as-a-Judge to rate how well the email matches the requested tone on a 1-10 scale, then normalizes to 0.0-1.0.
3. **Grammar & Fluency Score**: Uses LanguageTool error counts normalized by word count, then computes `1 - error_rate` (clamped to 0.0-1.0).

## Results Summary

| Metric | Model A Avg | Model B Avg | Winner |
|---|---|---|---|
""")
        for metric_name, (a_val, b_val) in metrics_summary.items():
            if a_val == b_val:
                m_winner = "Tie"
            else:
                m_winner = "Model A" if a_val > b_val else "Model B"
            f.write(f"| {metric_name} | {a_val:.3f} | {b_val:.3f} | {m_winner} |\n")

        f.write(f"""
## Key Findings

### Which model performed better?

{better_text}

{failure_heading}

{failure_intro}

- Fact Recall: {worst['fact_recall_score']:.3f}
- Tone Alignment: {worst['tone_alignment_score']:.3f}
- Grammar & Fluency: {worst['grammar_fluency_score']:.3f}

### Production Recommendation

{recommendation_text}
""")

    logger.info("Saved analysis report → %s", report_path)


# ═══════════════════════════════════════════════════════════════════════════
# Main Entry Point
# ═══════════════════════════════════════════════════════════════════════════

def main():
    """Run the full evaluation pipeline."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key == "your_groq_api_key_here":
        print("ERROR: Set GROQ_API_KEY in your .env file.")
        print("Get a free key at: https://console.groq.com")
        sys.exit(1)

    client = Groq(api_key=api_key)

    print("=" * 60)
    print("  Email Generation Assistant — Evaluation Pipeline")
    print("=" * 60)
    print()

    # --- Model A ---
    print(f"▶ Evaluating Model A: {MODELS['model_a']}")
    print("-" * 60)
    results_a, avg_a = run_evaluation("model_a", MODELS["model_a"], client)
    print(f"\n✓ Model A Average Composite Score: {avg_a:.3f}\n")

    # --- Model B ---
    print(f"▶ Evaluating Model B: {MODELS['model_b']}")
    print("-" * 60)
    results_b, avg_b = run_evaluation("model_b", MODELS["model_b"], client)
    print(f"\n✓ Model B Average Composite Score: {avg_b:.3f}\n")

    # --- Comparison ---
    generate_comparison_report(results_a, avg_a, results_b, avg_b)

    # --- Final summary ---
    print("=" * 60)
    print("  EVALUATION COMPLETE")
    print("=" * 60)
    print(f"  Model A ({MODELS['model_a']}):   {avg_a:.3f}")
    print(f"  Model B ({MODELS['model_b']}): {avg_b:.3f}")
    print(f"  Winner: {'Model A' if avg_a > avg_b else 'Model B'}")
    print()
    print(f"  Results saved to: {RESULTS_DIR}")
    print(f"  Report saved to:  {PROJECT_ROOT / 'report' / 'analysis_report.md'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
