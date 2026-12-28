#!/usr/bin/env python3
"""03 - Image Captioning using Moondream AI."""

import base64
import json
from pathlib import Path
import requests

API_KEY = Path("./MOONDREAM_API").read_text().strip()
ENDPOINT = "https://api.moondream.ai/v1/caption"
IMAGES = [Path("./motorcycle01.jpg"), Path("./motorcycle02.jpg")]
LENGTH = "normal"


def to_data_url(image_path: Path) -> str:
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def caption_image(image_url: str, length: str = LENGTH) -> dict:
    response = requests.post(
        ENDPOINT,
        headers={
            "Content-Type": "application/json",
            "X-Moondream-Auth": API_KEY,
        },
        json={"image_url": image_url, "length": length},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def main() -> None:
    results = []
    for img_path in IMAGES:
        results.append(
            {
                "image": str(img_path),
                "length": LENGTH,
                "response": caption_image(to_data_url(img_path), length=LENGTH),
            }
        )
    print(json.dumps(results))


if __name__ == "__main__":
    main()
