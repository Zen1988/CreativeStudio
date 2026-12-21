#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
"$SCRIPT_DIR/studio/launch.sh" "$@"
STATUS=$?
if [[ $STATUS -ne 0 ]]; then
  echo ""
  read -r -p "Creative Studio exited with status $STATUS. Press Return to close..." _
fi
exit $STATUS
