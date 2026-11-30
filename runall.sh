#!/bin/bash
# runs all 5 batches; survives agent session (started with setsid nohup)
cd /root/claude-autonomy/workspace/money/tess
for b in 1 2 3 4 5; do
  nice -n 19 ./venv/bin/python -W ignore pipeline.py batch-$b.csv out/batch-$b --workers 3 >> out/run-$b.log 2>&1
  echo "batch $b done $(date -u)" >> out/runall.log
done
