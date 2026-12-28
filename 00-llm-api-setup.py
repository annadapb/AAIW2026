#!/usr/bin/env python3
"""00 - Basic LLM API call to Google AI Studio (Gemini)."""

from pathlib import Path
import requests

API_KEY = Path("./GEMINI_API").read_text().strip()
MODEL = "gemini-2.5-flash"
ENDPOINT = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"


def main() -> None:
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": "Explain what an LLM API is in 3 concise bullet points."
                    }
                ]
            }
        ]
    }

    response = requests.post(
        ENDPOINT,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": API_KEY,
        },
        json=payload,
        timeout=60,
    )
    response.raise_for_status()

    data = response.json()
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    print(text)


if __name__ == "__main__":
    main()
