"""
Email Generator Module
======================

Core generation logic that interfaces with the Groq API to produce
professional emails. Supports multiple models for A/B comparison.

Supported models (Groq free tier):
  - llama-3.3-70b-versatile  (Meta Llama 3.3 70B)
  - llama-3.1-8b-instant     (Meta Llama 3.1 8B)
"""

import os
import logging
from typing import Optional

from groq import Groq
from dotenv import load_dotenv

from app.prompt_templates import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "llama-3.3-70b-versatile"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 1024


def _get_client() -> Groq:
    """Instantiate a Groq client. Raises if the API key is missing."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key == "your_groq_api_key_here":
        raise EnvironmentError(
            "GROQ_API_KEY is not set. "
            "Get a free key at https://console.groq.com and add it to your .env file."
        )
    return Groq(api_key=api_key)


def generate_email(
    intent: str,
    key_facts: list[str],
    tone: str,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    client: Optional[Groq] = None,
) -> dict:
    """
    Generate a professional email using the specified Groq-hosted LLM.

    Parameters
    ----------
    intent : str
        The core purpose of the email (e.g., "Follow up after meeting").
    key_facts : list[str]
        Bullet-point facts that must appear in the generated email.
    tone : str
        Desired emotional register (e.g., "Formal", "Urgent", "Casual").
    model : str
        Groq model identifier. Defaults to llama-3.3-70b-versatile.
    temperature : float
        Sampling temperature. Lower = more deterministic.
    max_tokens : int
        Maximum tokens in the response.
    client : Groq, optional
        Pre-initialized Groq client. Created automatically if None.

    Returns
    -------
    dict
        Keys: model, reasoning, email, raw_output
    """
    if client is None:
        client = _get_client()

    # Format key facts as a bulleted list for the prompt
    facts_formatted = "\n".join(f"- {fact.strip()}" for fact in key_facts)

    user_prompt = USER_PROMPT_TEMPLATE.format(
        intent=intent,
        key_facts=facts_formatted,
        tone=tone,
    )

    logger.info("Generating email with model=%s | intent=%s | tone=%s", model, intent, tone)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )

    raw_output = response.choices[0].message.content

    # ------------------------------------------------------------------
    # Parse the response into reasoning and email sections
    # The prompt enforces "Reasoning:" and "Email:" headers.
    # ------------------------------------------------------------------
    reasoning = ""
    email_text = raw_output.strip()

    if "Email:" in raw_output:
        parts = raw_output.split("Email:", 1)
        reasoning = parts[0].strip()
        email_text = parts[1].strip()

        # Clean up the "Reasoning:" prefix if present
        if reasoning.lower().startswith("reasoning:"):
            reasoning = reasoning[len("Reasoning:"):].strip()

    return {
        "model": model,
        "reasoning": reasoning,
        "email": email_text,
        "raw_output": raw_output,
    }
