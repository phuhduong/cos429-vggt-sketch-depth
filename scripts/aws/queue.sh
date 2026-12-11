#!/bin/bash
# Run sketch-data arms one after another on a single-GPU AWS box.
# Usage: nohup bash scripts/aws/queue.sh E3 E4 > runs/sketchdata/logs/aws-queue.log 2>&1 &
# Each arm logs to runs/sketchdata/logs/<arm>-aws.log; a failed arm stops the queue
# (rerunning resumes from last.pt, like the Adroit jobs).
set -uo pipefail
cd "$(dirname "$0")/../.."
mkdir -p runs/sketchdata/logs
for NAME in "$@"; do
  # scripts/dedupe_arms.py drops this marker when the arm already started on another cluster.
  if [ -f "runs/sketchdata/$NAME/ELSEWHERE" ]; then echo "$(date -Is) skip $NAME ($(cat runs/sketchdata/$NAME/ELSEWHERE))"; continue; fi
  echo "$(date -Is) start $NAME"
  if bash scripts/aws/run_e.sh "$NAME" >> "runs/sketchdata/logs/$NAME-aws.log" 2>&1; then
    echo "$(date -Is) done $NAME"
  else
    echo "$(date -Is) FAILED $NAME (see runs/sketchdata/logs/$NAME-aws.log)"; exit 1
  fi
done
