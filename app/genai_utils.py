"""
utils/genai_utils.py
Groq-powered generative AI utilities for CustIntel.
Replaces the previous Gemini (google-generativeai) implementation.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from groq import Groq

logger = logging.getLogger(__name__)

# Shared Groq client — initialised lazily via configure_groq()
_groq_client: Optional[Groq] = None
_groq_model: str = "llama3-8b-8192"


def configure_groq(api_key: str, model: str = "llama3-8b-8192") -> None:
    """Initialise the global Groq client.

    Parameters
    ----------
    api_key:
        Groq API key (https://console.groq.com).
    model:
        Groq model ID. Defaults to ``llama3-8b-8192``.
    """
    global _groq_client, _groq_model
    _groq_client = Groq(api_key=api_key)
    _groq_model = model


def _get_client(api_key: Optional[str] = None) -> Groq:
    """Return the global client, (re-)initialising it when an api_key is supplied."""
    global _groq_client
    if api_key:
        configure_groq(api_key)
    if _groq_client is None:
        raise RuntimeError(
            "Groq client not initialised. Call configure_groq(api_key) first "
            "or pass api_key to the function directly."
        )
    return _groq_client


# ============================================================
# Review summariser
# ============================================================

def summarize_reviews(
    product_category: str,
    reviews_list: List[str],
    api_key: Optional[str] = None,
    max_reviews: int = 80,
    model: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Summarise product reviews into structured business insights via Groq.

    Parameters
    ----------
    product_category:
        Human-readable category label for the prompt context.
    reviews_list:
        Raw review comment strings.
    api_key:
        Groq API key (overrides configured client if supplied).
    max_reviews:
        Maximum number of reviews to send (keeps token usage bounded).
    model:
        Override the model; falls back to the configured/default model.

    Returns
    -------
    dict | None
        Parsed JSON dict with keys: overall_sentiment, sentiment_score,
        top_praise_themes, top_complaint_themes, executive_summary,
        recommended_action.  Returns None on failure.
    """
    client = _get_client(api_key)
    active_model = model or _groq_model

    sampled = reviews_list[:max_reviews]
    reviews_text = "\n".join(f"- {r}" for r in sampled if isinstance(r, str) and r.strip())

    prompt = f"""You are a business intelligence analyst.  Analyse the following customer reviews for the product category "{product_category}" and return a JSON object with these exact keys:

{{
  "overall_sentiment": "<Positive|Neutral|Negative>",
  "sentiment_score": <float between -1.0 and 1.0>,
  "top_praise_themes": ["<theme>", "<theme>", "<theme>"],
  "top_complaint_themes": ["<theme>", "<theme>", "<theme>"],
  "executive_summary": "<2-3 sentence summary>",
  "recommended_action": "<1-2 sentence action>"
}}

Return ONLY valid JSON, no markdown fences, no commentary.

Reviews:
{reviews_text}
"""

    try:
        response = client.chat.completions.create(
            model=active_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=512,
        )
        raw = response.choices[0].message.content.strip()
        # Strip accidental markdown fences
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning("Groq returned non-JSON for review summary: %s", exc)
        return None
    except Exception as exc:
        logger.error("Groq review summarisation failed: %s", exc)
        return None


# ============================================================
# BI Chatbot
# ============================================================

_SYSTEM_PROMPT = """You are CustIntel BI Assistant, an AI powered by Groq.
You answer questions STRICTLY based on the customer data context provided below.
Do NOT fabricate numbers or facts not present in the context.
Be concise (3-5 sentences max unless a table is clearly more helpful).
Format numbers clearly.  Respond in plain text.

=== DATA CONTEXT ===
{context}
===================
"""


class CustIntelChatbot:
    """Groq-backed conversational BI chatbot for CustIntel.

    Parameters
    ----------
    data_context:
        Dictionary of pre-computed data facts (KPIs, segments, etc.).
    api_key:
        Groq API key.
    model:
        Groq model ID.  Defaults to ``llama3-8b-8192``.
    max_history:
        Number of conversational turns to retain (keeps token usage bounded).
    """

    def __init__(
        self,
        data_context: Dict[str, Any],
        api_key: str,
        model: str = "llama3-8b-8192",
        max_history: int = 10,
    ) -> None:
        self._client = Groq(api_key=api_key)
        self._model = model
        self._max_history = max_history
        self._history: List[Dict[str, str]] = []
        self._system = _SYSTEM_PROMPT.format(context=json.dumps(data_context, indent=2, default=str))

    def chat(self, user_message: str) -> str:
        """Send a user message and return the assistant reply.

        Parameters
        ----------
        user_message:
            The user's question or statement.

        Returns
        -------
        str
            Assistant reply text.
        """
        self._history.append({"role": "user", "content": user_message})

        messages = [{"role": "system", "content": self._system}] + self._history[-(self._max_history * 2):]

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=0.3,
                max_tokens=512,
            )
            reply = response.choices[0].message.content.strip()
        except Exception as exc:
            logger.error("Groq chat failed: %s", exc)
            reply = (
                "I'm unable to answer right now due to a connection issue. "
                "Please check your Groq API key and try again."
            )

        self._history.append({"role": "assistant", "content": reply})
        return reply

    def reset(self) -> None:
        """Clear conversation history."""
        self._history = []
