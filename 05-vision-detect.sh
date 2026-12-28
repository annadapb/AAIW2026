#!/usr/bin/env bash
set -euo pipefail

# Read the Moondream API key from ./MOONDREAM_API
API_KEY="$(tr -d '[:space:]' < ./MOONDREAM_API)"
DETECT_ENDPOINT="https://api.moondream.ai/v1/detect"
QUERY_ENDPOINT="https://api.moondream.ai/v1/query"
OBJECT="license plate"
QUESTION="What are the exact characters on each license plate in this image? List each plate clearly."

TMP_PAYLOAD="$(mktemp)"
trap 'rm -f "${TMP_PAYLOAD}"' EXIT

FIRST=1
printf '['

for IMG in ./motorcycle01.jpg ./motorcycle02.jpg; do
  B64_IMG="$(base64 -w 0 "${IMG}")"

  cat > "${TMP_PAYLOAD}" <<EOF
{
  "image_url": "data:image/jpeg;base64,${B64_IMG}",
  "object": "${OBJECT}"
}
EOF
  DETECT_RESP="$(curl -sS -X POST "${DETECT_ENDPOINT}" \
    -H "Content-Type: application/json" \
    -H "X-Moondream-Auth: ${API_KEY}" \
    --data-binary "@${TMP_PAYLOAD}")"

  cat > "${TMP_PAYLOAD}" <<EOF
{
  "image_url": "data:image/jpeg;base64,${B64_IMG}",
  "question": "${QUESTION}"
}
EOF
  QUERY_RESP="$(curl -sS -X POST "${QUERY_ENDPOINT}" \
    -H "Content-Type: application/json" \
    -H "X-Moondream-Auth: ${API_KEY}" \
    --data-binary "@${TMP_PAYLOAD}")"

  if [ "${FIRST}" -eq 0 ]; then
    printf ','
  fi
  FIRST=0

  printf '{"image":"%s","object":"%s","detect":%s,"question":"%s","query":%s}' \
    "${IMG}" "${OBJECT}" "${DETECT_RESP}" "${QUESTION}" "${QUERY_RESP}"
done

printf ']\n'
