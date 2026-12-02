#!/bin/bash
# Runs a jobs file one line at a time, skipping any job whose result JSON already exists (so it resumes).
# Usage: ./run_queue.sh jobs.txt        (the jobs file lives in experiments/)
cd "$(dirname "$0")/experiments"; mkdir -p results
while IFS= read -r job; do
  [ -z "$job" ] && continue
  set -- $job; out=$(python expected_name.py "$@"); [ -e "results/$out.json" ] && continue
  python "$@" || echo "FAILED: $job"
done < "${1:-jobs.txt}"
