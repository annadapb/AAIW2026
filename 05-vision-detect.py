#!/usr/bin/env python3
"""05 - Detect license plates, crop them, and read plate numbers with Moondream AI."""

import base64
import io
import json
from pathlib import Path
from PIL import Image
import requests

API_KEY = Path("./MOONDREAM_API").read_text().strip()
DETECT_ENDPOINT = "https://api.moondream.ai/v1/detect"
QUERY_ENDPOINT = "https://api.moondream.ai/v1/query"
IMAGES = [Path("./motorcycle01.jpg"), Path("./motorcycle02.jpg")]
TARGET_OBJECT = "license plate"
QUESTION = "Read the exact alphanumeric characters on this license plate."


def image_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def detect_objects(image_url: str, target: str) -> dict:
    response = requests.post(
        DETECT_ENDPOINT,
        headers={
            "Content-Type": "application/json",
            "X-Moondream-Auth": API_KEY,
        },
        json={"image_url": image_url, "object": target},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def read_plate(crop: Image.Image) -> dict:
    response = requests.post(
        QUERY_ENDPOINT,
        headers={
            "Content-Type": "application/json",
            "X-Moondream-Auth": API_KEY,
        },
        json={
            "image_url": image_to_data_url(crop),
            "question": QUESTION,
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def main() -> None:
    results = []
    for img_path in IMAGES:
        with Image.open(img_path) as img:
            width, height = img.size
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            image_url = f"data:image/jpeg;base64,{b64}"

            detect_resp = detect_objects(image_url, TARGET_OBJECT)
            plates = []
            for box in detect_resp.get("objects", []):
                x1 = max(0, int(box["x_min"] * width))
                y1 = max(0, int(box["y_min"] * height))
                x2 = min(width, int(box["x_max"] * width))
                y2 = min(height, int(box["y_max"] * height))

                crop = img.crop((x1, y1, x2, y2))
                query_resp = read_plate(crop)
                plates.append(
                    {
                        "bbox_px": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                        "question": QUESTION,
                        "plate": query_resp.get("answer", "").strip(),
                        "query_response": query_resp,
                    }
                )

            results.append(
                {
                    "image": str(img_path),
                    "object": TARGET_OBJECT,
                    "detect_response": detect_resp,
                    "plates": plates,
                }
            )
    print(json.dumps(results))


if __name__ == "__main__":
    main()
