"""
Custom Evaluation Metrics for Email Generation Assistant
=========================================================

This module implements three custom metrics designed specifically for
evaluating the quality of AI-generated professional emails.

Metrics Overview
----------------
1. **Fact Recall Score** (Automated — Semantic Similarity)
   Measures what percentage of required Key Facts are captured in the
   generated email, using sentence-level cosine similarity.

2. **Tone Alignment Score** (LLM-as-a-Judge)
   Uses a secondary LLM call to rate how well the generated email's
   tone matches the requested tone on a 1–10 scale.

3. **Grammar & Fluency Score** (Automated — Rule-Based NLP)
   Counts grammar/spelling errors with LanguageTool and normalizes
   by word count to produce a fluency score.

All metrics return a float in the range [0.0, 1.0] where 1.0 is perfect.
"""

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy-loaded singletons to avoid heavy imports at module level
# ---------------------------------------------------------------------------
_sentence_model = None
_language_tool = None


def _get_sentence_model():
    """Lazy-load the sentence-transformer model (downloads ~90 MB on first run)."""
    global _sentence_model
    if _sentence_model is None:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading sentence-transformer model 'all-MiniLM-L6-v2'...")
        _sentence_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _sentence_model


def _get_language_tool():
    """Lazy-load the LanguageTool grammar checker."""
    global _language_tool
    if _language_tool is None:
        import language_tool_python
        logger.info("Initializing LanguageTool (en-US)...")
        _language_tool = language_tool_python.LanguageTool("en-US")
    return _language_tool


# ═══════════════════════════════════════════════════════════════════════════
# METRIC 1: Fact Recall Score
# ═══════════════════════════════════════════════════════════════════════════

def fact_recall_score(
    email: str,
    key_facts: list[str],
    threshold: float = 0.55,
) -> float:
    """
    Measure what fraction of required Key Facts appear in the generated email.

    **Definition:**
    For each Key Fact, we compute the maximum cosine similarity between the
    fact embedding and every sentence in the email. A fact is considered
    "recalled" if its best-match similarity exceeds the threshold.

    **Logic:**
    1. Split the email into individual sentences.
    2. Encode all sentences and each fact using `all-MiniLM-L6-v2`.
    3. For each fact, find the max cosine similarity across all sentences.
    4. Count how many facts exceed the threshold.
    5. Return `recalled / total`.

    Using sentence-level matching (rather than whole-email matching) avoids
    dilution in long emails and provides more accurate recall detection.

    Parameters
    ----------
    email : str
        The generated email text.
    key_facts : list[str]
        The required facts that should appear in the email.
    threshold : float
        Minimum cosine similarity to count a fact as recalled. Default 0.55.

    Returns
    -------
    float
        Score in [0.0, 1.0].
    """
    from sentence_transformers import util

    if not key_facts:
        return 1.0
    if not email.strip():
        return 0.0

    model = _get_sentence_model()

    # Split email into sentences for granular matching
    sentences = re.split(r'(?<=[.!?])\s+', email.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

    # Fallback: if splitting fails, treat the whole email as one chunk
    if not sentences:
        sentences = [email.strip()]

    sentence_embeddings = model.encode(sentences, convert_to_tensor=True)
    recalled = 0

    for fact in key_facts:
        fact_embedding = model.encode(fact, convert_to_tensor=True)
        similarities = util.cos_sim(fact_embedding, sentence_embeddings)
        max_sim = similarities.max().item()

        logger.debug("Fact: '%s' | Max similarity: %.3f", fact[:60], max_sim)

        if max_sim >= threshold:
            recalled += 1

    score = round(recalled / len(key_facts), 3)
    logger.info("Fact Recall: %d/%d facts recalled (score=%.3f)", recalled, len(key_facts), score)
    return score


# ═══════════════════════════════════════════════════════════════════════════
# METRIC 2: Tone Alignment Score  (LLM-as-a-Judge)
# ═══════════════════════════════════════════════════════════════════════════

def tone_alignment_score(
    email: str,
    requested_tone: str,
    client,
    model: str = "llama-3.3-70b-versatile",
) -> float:
    """
    Rate how well the generated email matches the requested tone.

    **Definition:**
    Uses the LLM-as-a-Judge paradigm — we send the email and the target
    tone to the LLM and ask it to rate alignment on a 1–10 scale.

    **Logic:**
    1. Construct a judge prompt with clear rubric.
    2. Call the LLM with temperature=0 for deterministic scoring.
    3. Parse the integer response.
    4. Normalize to [0.0, 1.0] by dividing by 10.

    This approach captures nuanced tone attributes (warmth, urgency,
    formality) that rule-based methods cannot reliably detect.

    Parameters
    ----------
    email : str
        The generated email text.
    requested_tone : str
        The tone the email should exhibit (e.g., "Formal and apologetic").
    client : groq.Groq
        An initialized Groq client.
    model : str
        The model to use as the judge.

    Returns
    -------
    float
        Score in [0.0, 1.0].
    """
    judge_prompt = f"""You are an expert evaluator of professional email communication.

Your task: Rate how well the following email matches the REQUESTED TONE.

═══ REQUESTED TONE ═══
{requested_tone}

═══ EMAIL TO EVALUATE ═══
{email}

═══ SCORING RUBRIC ═══
10 = Perfect tone match — word choice, formality level, and emotional register all align flawlessly.
8-9 = Strong match — overall tone is correct with very minor deviations.
6-7 = Acceptable — tone is mostly right but noticeable inconsistencies exist.
4-5 = Weak — tone partially matches but significant misalignment is present.
1-3 = Poor — tone is largely wrong or inappropriate for the request.

Respond with ONLY a single integer from 1 to 10. No explanation, no extra text."""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": judge_prompt}],
            temperature=0,
            max_tokens=5,
        )
        raw = response.choices[0].message.content.strip()

        # Extract the first integer found in the response
        match = re.search(r'\b(\d{1,2})\b', raw)
        if match:
            score = int(match.group(1))
            score = max(1, min(10, score))  # Clamp to [1, 10]
            result = round(score / 10, 3)
        else:
            logger.warning("Could not parse tone score from: '%s'. Defaulting to 0.5", raw)
            result = 0.5

    except Exception as e:
        logger.error("Tone alignment scoring failed: %s", e)
        result = 0.5

    logger.info("Tone Alignment: requested='%s' | score=%.3f", requested_tone, result)
    return result


# ═══════════════════════════════════════════════════════════════════════════
# METRIC 3: Grammar & Fluency Score
# ═══════════════════════════════════════════════════════════════════════════

def grammar_fluency_score(email: str) -> float:
    """
    Measure the grammatical correctness and fluency of the email.

    **Definition:**
    Count grammar, spelling, and style errors using LanguageTool (a
    rule-based NLP engine with 5,000+ patterns), then normalize by
    the email's word count.

    **Logic:**
    1. Run LanguageTool's `check()` on the email text.
    2. Filter out false positives from common email conventions
       (e.g., "[Your Name]", subject lines, salutations).
    3. Compute error_rate = filtered_errors / word_count.
    4. Return `max(0.0, 1.0 - error_rate)`, clamped to [0.0, 1.0].

    A score of 1.0 means zero errors; 0.9 means roughly 1 error per
    10 words, etc.

    Parameters
    ----------
    email : str
        The generated email text.

    Returns
    -------
    float
        Score in [0.0, 1.0].
    """
    if not email.strip():
        return 0.0

    try:
        tool = _get_language_tool()
        matches = tool.check(email)

        # Filter out false positives common in email templates
        # (e.g., placeholder names like [Your Name], subject line fragments)
        filtered_matches = []
        ignore_rules = {
            "UPPERCASE_SENTENCE_START",  # Subject lines often lack periods before them
            "COMMA_PARENTHESIS_WHITESPACE",
            "EN_QUOTES",  # Smart quotes vs straight quotes
        }
        for m in matches:
            if m.ruleId not in ignore_rules:
                filtered_matches.append(m)

        word_count = len(email.split())
        if word_count == 0:
            return 0.0

        error_rate = len(filtered_matches) / word_count
        score = max(0.0, round(1.0 - error_rate, 3))

        logger.info(
            "Grammar & Fluency: %d errors in %d words (score=%.3f)",
            len(filtered_matches), word_count, score,
        )
        return score

    except Exception as e:
        logger.error("Grammar scoring failed: %s. Returning 0.5 as fallback.", e)
        return 0.5
