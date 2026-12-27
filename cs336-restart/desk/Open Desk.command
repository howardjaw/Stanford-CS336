#!/bin/zsh
set -eu
cd "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export PORT=6336
url="http://127.0.0.1:$PORT/"
desk_ready() {
  /usr/bin/curl --fail --silent --max-time 1 -H "Sec-Fetch-Dest: document" "$url" | /usr/bin/grep -q "CS336 Desk"
}
if desk_ready; then
  /usr/bin/open "$url"
  exit 0
fi
if [[ ! -f node_modules/pyodide/pyodide.js ]]; then
  npm ci --no-fund --no-audit
fi
(
  for attempt in {1..40}; do
    if desk_ready; then
      /usr/bin/open "$url"
      break
    fi
    sleep 0.25
  done
) &
echo "Leave this window open while using CS336 Desk. Press Ctrl+C to stop."
exec node server.mjs
