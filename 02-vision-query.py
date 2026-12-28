#!/usr/bin/env python3
"""02 - Vision Query (VQA) using Moondream AI."""

import base64
import json
from pathlib import Path
import requests

API_KEY = Path("./MOONDREAM_API").read_text().strip()
ENDPOINT = "https://api.moondream.ai/v1/query"
IMAGES = [Path("./motorcycle01.jpg"), Path("./motorcycle02.jpg")]
QUESTIONS = [
    "What is in this image?",
    "Read all motorcycle license plate numbers visible in this image.",
]


def to_data_url(image_path: Path) -> str:
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def query_image(image_url: str, question: str) -> dict:
    response = requests.post(
        ENDPOINT,
        headers={
            "Content-Type": "application/json",
            "X-Moondream-Auth": API_KEY,
        },
        json={"image_url": image_url, "question": question},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def main() -> None:
    results = []
    for img_path in IMAGES:
        image_url = to_data_url(img_path)
        for question in QUESTIONS:
            results.append(
                {
                    "image": str(img_path),
                    "question": question,
                    "response": query_image(image_url, question),
                }
            )
    print(json.dumps(results))


if __name__ == "__main__":
    main()
