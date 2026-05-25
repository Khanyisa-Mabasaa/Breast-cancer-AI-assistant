from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv

from model_utils import DISCLAIMER


load_dotenv()


SYSTEM_PROMPT = f"""
You are Breast Cancer AI Assistant, an educational assistant explaining outputs from a machine-learning demo.
You must not diagnose, treat, or claim medical certainty.
Answer only from the supplied model output, uploaded/manual values, and model metrics.
Use plain English for beginners.
Always encourage discussing medical concerns with a qualified healthcare professional.
Include this safety message when relevant: {DISCLAIMER}
"""


def build_context(prediction_context: dict[str, Any] | None, metadata: dict[str, Any]) -> str:
    context = {
        "latest_prediction": prediction_context or {},
        "model_metrics": {
            "accuracy": metadata.get("accuracy"),
            "confusion_matrix": metadata.get("confusion_matrix"),
            "model_type": metadata.get("model_type"),
            "epochs_trained": metadata.get("epochs_trained"),
            "test_size": metadata.get("test_size"),
        },
        "target_labels": metadata.get("target_labels"),
    }
    return str(context)


def safe_fallback_answer(question: str, prediction_context: dict[str, Any] | None, metadata: dict[str, Any]) -> str:
    latest = (prediction_context or {}).get("results", [{}])[0]
    prediction = latest.get("prediction", "not available")
    confidence = latest.get("confidence")
    accuracy = metadata.get("accuracy")

    parts = [
        "I can explain the model output, but the OpenAI API key is not configured, so this is a built-in safe explanation.",
        f"The latest model prediction is `{prediction}`.",
    ]
    if confidence is not None:
        parts.append(f"The model confidence for that class is about {float(confidence) * 100:.1f}%.")
    if accuracy is not None:
        parts.append(f"The saved test accuracy is about {float(accuracy) * 100:.1f}%.")
    parts.append(
        "This is a machine-learning estimate from the breast cancer dataset features, not a medical diagnosis."
    )
    parts.append(
        "For health decisions or symptoms, please consult a qualified healthcare professional."
    )
    parts.append(DISCLAIMER)
    return " ".join(parts)


async def answer_question(
    question: str,
    prediction_context: dict[str, Any] | None,
    metadata: dict[str, Any],
) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    if not api_key:
        return safe_fallback_answer(question, prediction_context, metadata)

    try:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=api_key)
        response = await client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT.strip()},
                {
                    "role": "user",
                    "content": (
                        "Context:\n"
                        + build_context(prediction_context, metadata)
                        + "\n\nUser question:\n"
                        + question
                    ),
                },
            ],
            temperature=0.2,
            max_tokens=450,
        )
        return response.choices[0].message.content or safe_fallback_answer(
            question, prediction_context, metadata
        )
    except Exception as exc:
        return (
            "I could not reach the LLM service right now. "
            + safe_fallback_answer(question, prediction_context, metadata)
            + f" Technical note: {exc}"
        )
