#!/bin/bash
# One-line-per-item overnight status (used by the remote monitor).
cd /scratch/network/$USER/vggt-benchmark
n=$(ls data/adaptation20k-preparation/fetched 2>/dev/null | wc -l)
alive=$(pgrep -u $USER -f "prepare_adaptation20k fetch" >/dev/null && echo running || echo stopped)
echo "fetch ${alive} $((n/1000))k $(grep -h '^EXIT' runs/data20k/fetch.log | tail -1)"
sacct -u $USER -S 2026-12-10T02:00 -X -n -P --format=JobID,JobName,State,ExitCode 2>/dev/null \
  | grep -vE 'PENDING|RUNNING|interactive' | awk -F'|' '{print "job",$1,$2,$3,$4}'
for d in runs/adroit/*/DONE; do [ -f "$d" ] && echo "done $(basename $(dirname $d))"; done
grep -lE 'Traceback|Error|error:|Killed|CANCELLED|DUE TO TIME' runs/adroit/logs/*.log runs/data20k/*.log 2>/dev/null | sed 's/^/errorlog /'
