#!/usr/bin/env python3
"""04 - Object Pointing using Moondream AI."""

import base64
import json
from pathlib import Path
from PIL import Image
import requests

API_KEY = Path("./MOONDREAM_API").read_text().strip()
ENDPOINT = "https://api.moondream.ai/v1/point"
IMAGES = [Path("./motorcycle01.jpg"), Path("./motorcycle02.jpg")]
TARGET_OBJECT = "license plate"


def to_data_url(image_path: Path) -> str:
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def point_objects(image_url: str, target: str) -> dict:
    response = requests.post(
        ENDPOINT,
        headers={
            "Content-Type": "application/json",
            "X-Moondream-Auth": API_KEY,
        },
        json={"image_url": image_url, "object": target},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def main() -> None:
    results = []
    for img_path in IMAGES:
        with Image.open(img_path) as img:
            width, height = img.size

        resp = point_objects(to_data_url(img_path), TARGET_OBJECT)
        pixel_points = [
            {"x": int(pt["x"] * width), "y": int(pt["y"] * height)}
            for pt in resp.get("points", [])
        ]
        results.append(
            {
                "image": str(img_path),
                "object": TARGET_OBJECT,
                "pixel_points": pixel_points,
                "response": resp,
            }
        )
    print(json.dumps(results))


if __name__ == "__main__":
    main()
