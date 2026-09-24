#!/usr/bin/env bash

# Usage:
#   ./send_telegram.sh "Hello from bash"

export TELEGRAM_BOT_TOKEN="YOUR_BOT_TOKEN_HERE"
export TELEGRAM_USER_ID="YOUR_USER_ID_HERE"

set -euo pipefail

if [[ -z "${TELEGRAM_BOT_TOKEN:-}" ]]; then
    echo "Error: TELEGRAM_BOT_TOKEN is not set"
    exit 1
fi

if [[ -z "${TELEGRAM_USER_ID:-}" ]]; then
    echo "Error: TELEGRAM_USER_ID is not set"
    exit 1
fi

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 \"message\""
    exit 1
fi

MESSAGE="$*"

# Escape characters that are special in Telegram HTML
MESSAGE=$(printf '%s' "$MESSAGE" \
    | sed \
        -e 's/&/\&amp;/g' \
        -e 's/</\&lt;/g' \
        -e 's/>/\&gt;/g')

curl -sS -X POST \
    "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/sendMessage" \
    -d "chat_id=${TELEGRAM_USER_ID}" \
    --data-urlencode "parse_mode=HTML" \
    --data-urlencode "text=<pre>${MESSAGE}</pre>"

echo ""
