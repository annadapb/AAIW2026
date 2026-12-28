#!/usr/bin/env bash
set -euo pipefail

# Read the Moondream API key from ./MOONDREAM_API
API_KEY="$(tr -d '[:space:]' < ./MOONDREAM_API)"
ENDPOINT="https://api.moondream.ai/v1/point"
OBJECT="license plate"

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
  RESP="$(curl -sS -X POST "${ENDPOINT}" \
    -H "Content-Type: application/json" \
    -H "X-Moondream-Auth: ${API_KEY}" \
    --data-binary "@${TMP_PAYLOAD}")"

  if [ "${FIRST}" -eq 0 ]; then
    printf ','
  fi
  FIRST=0

  printf '{"image":"%s","object":"%s","response":%s}' "${IMG}" "${OBJECT}" "${RESP}"
done

printf ']\n'
