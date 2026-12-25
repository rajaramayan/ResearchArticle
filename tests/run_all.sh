#!/usr/bin/env bash
# Runs the five independent test files, at most three at a time so a small computer is not overloaded. Usage: bash tests/run_all.sh
cd "$(dirname "$0")/.." || exit 1
python=.venv/Scripts/python; [ -x "$python" ] || python=.venv/bin/python; [ -x "$python" ] || python=python
logs=$(mktemp -d); pids=()
for part in workflow agents services notifications interface; do
  while [ "$(jobs -rp | wc -l)" -ge 3 ]; do sleep 0.5; done
  "$python" -m pytest "tests/test_$part.py" --tb=short -p no:cacheprovider >"$logs/$part.log" 2>&1 & pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
for log in "$logs"/*.log; do echo "== $(basename "$log" .log)"; tail -n "${LINES_SHOWN:-60}" "$log" | cut -c1-230; done
rm -rf "$logs"
exit $status
