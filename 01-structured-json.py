#!/usr/bin/env python3
"""01 - Evaluate a handwritten PDF assignment and return structured JSON."""

import base64
import json
from pathlib import Path
from typing import Dict

import requests
from pydantic import BaseModel, Field

API_KEY = Path("./GEMINI_API").read_text().strip()
MODEL = "gemini-2.5-flash"
ENDPOINT = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
PDF_PATH = Path("./student-assignment.pdf")


class AssignmentEvaluation(BaseModel):
    name: str = Field(description="Student's full name")
    roll_number: str = Field(description="Student's roll number")
    points: Dict[str, Dict[str, float]] = Field(
        description=(
            "Map of question number (e.g. '1', '2', '3', '4') to sub-part "
            "scores (e.g. 'a', 'b', 'c')"
        )
    )


def main() -> None:
    pdf_b64 = base64.b64encode(PDF_PATH.read_bytes()).decode("ascii")

    prompt = (
        "You are a strict and fair university teaching assistant grading this "
        "handwritten Big Data Analytics (BDA) assignment. Extract the student's "
        "name and roll number, then evaluate every question and sub-question out "
        "of 10 points each (for questions without explicit lettered sub-parts, "
        'place the score under sub-part "a"). Return ONLY valid JSON matching '
        "the schema."
    )

    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": "application/pdf",
                            "data": pdf_b64,
                        }
                    },
                    {"text": prompt},
                ]
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseJsonSchema": AssignmentEvaluation.model_json_schema(),
        },
    }

    response = requests.post(
        ENDPOINT,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": API_KEY,
        },
        json=payload,
        timeout=120,
    )
    response.raise_for_status()

    data = response.json()
    raw_json = data["candidates"][0]["content"]["parts"][0]["text"]

    # Validate the structured output against our Pydantic model
    result = AssignmentEvaluation.model_validate_json(raw_json)
    print(json.dumps(result.model_dump(), indent=2))


if __name__ == "__main__":
    main()
