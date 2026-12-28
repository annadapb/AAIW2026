#!/usr/bin/env bash
set -euo pipefail

# Read the Gemini API key from ./GEMINI_API (stripping any whitespace/newlines)
API_KEY="$(tr -d '[:space:]' < ./GEMINI_API)"
MODEL="gemini-2.5-flash"
ENDPOINT="https://generativelanguage.googleapis.com/v1beta/models/${MODEL}:generateContent"

curl -sS -X POST "${ENDPOINT}" \
  -H "Content-Type: application/json" \
  -H "x-goog-api-key: ${API_KEY}" \
  -d '{
    "contents": [
      {
        "parts": [
          {
            "text": "Explain what an LLM API is in 3 concise bullet points."
          }
        ]
      }
    ]
  }'
