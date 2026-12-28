#!/usr/bin/env bash
set -euo pipefail

# Read the Gemini API key from ./GEMINI_API
API_KEY="$(tr -d '[:space:]' < ./GEMINI_API)"
MODEL="gemini-2.5-flash"
ENDPOINT="https://generativelanguage.googleapis.com/v1beta/models/${MODEL}:generateContent"
PDF_FILE="./student-assignment.pdf"

# Create a temporary file for the JSON payload (avoids ARG_MAX limits for large PDFs)
TMP_PAYLOAD="$(mktemp)"
trap 'rm -f "${TMP_PAYLOAD}"' EXIT

B64_PDF="$(base64 -w 0 "${PDF_FILE}")"

cat > "${TMP_PAYLOAD}" <<EOF
{
  "contents": [
    {
      "parts": [
        {
          "inline_data": {
            "mime_type": "application/pdf",
            "data": "${B64_PDF}"
          }
        },
        {
          "text": "You are a strict and fair university teaching assistant grading this handwritten Big Data Analytics (BDA) assignment. Extract the student's name and roll number, then evaluate every question and sub-question out of 10 points each (for questions without explicit lettered sub-parts, place the score under sub-part \"a\"). Return ONLY valid JSON matching the schema."
        }
      ]
    }
  ],
  "generationConfig": {
    "responseMimeType": "application/json",
    "responseJsonSchema": {
      "type": "object",
      "properties": {
        "name": {
          "type": "string",
          "description": "Student's full name"
        },
        "roll_number": {
          "type": "string",
          "description": "Student's roll number"
        },
        "points": {
          "type": "object",
          "description": "Map of question number (e.g. '1', '2', '3', '4') to sub-part scores (e.g. 'a', 'b', 'c')",
          "additionalProperties": {
            "type": "object",
            "additionalProperties": {
              "type": "number"
            }
          }
        }
      },
      "required": ["name", "roll_number", "points"],
      "additionalProperties": false
    }
  }
}
EOF

# Call Gemini API and extract the structured JSON text from the first candidate
curl -sS -X POST "${ENDPOINT}" \
  -H "Content-Type: application/json" \
  -H "x-goog-api-key: ${API_KEY}" \
  --data-binary "@${TMP_PAYLOAD}" \
  | python3 -c "
import json, sys
resp = json.load(sys.stdin)
if 'candidates' not in resp:
    print(json.dumps(resp, indent=2))
    sys.exit(1)
text = resp['candidates'][0]['content']['parts'][0]['text']
print(json.dumps(json.loads(text), indent=2))
"
