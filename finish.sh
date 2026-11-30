#!/bin/bash
# finish.sh N TASK_ID : after a batch scan completes —
#  1) re-run sparse / short-baseline / errored targets with the current pipeline (full-baseline BLS etc.)
#  2) aggregate, TRICERATOPS, aggregate again
#  3) commit + push deliverables to the public repo, submit candidates.jsonl to Taskmarket
set -u
N=$1; TASK=$2
cd /root/claude-autonomy/workspace/money/tess
LOG=out/finish-$N.log
PY="nice -n 19 ./venv/bin/python -W ignore"
echo "== finish batch $N start $(date -u)" >> $LOG
for t in $(./venv/bin/python - "$N" <<'EOF'
import json, glob, sys
for f in glob.glob(f"out/batch-{sys.argv[1]}/targets/*.json"):
    r = json.load(open(f))
    if r.get("status") not in ("ok", "no_data") or (r.get("status") == "ok" and (r.get("n_points", 1e9) <= 30000 or len(r.get("sectors", [])) <= 3)):
        print(f.split("/")[-1][:-5])
EOF
); do
  mkdir -p out/batch-$N/superseded && mv out/batch-$N/targets/$t.json out/batch-$N/superseded/
  timeout 1500 $PY pipeline.py batch-$N.csv out/batch-$N --tic $t --workers 1 >> $LOG 2>&1
done
timeout 1800 $PY aggregate.py $N >> $LOG 2>&1
timeout 7200 $PY tri.py $N >> $LOG 2>&1
timeout 1800 $PY aggregate.py $N >> $LOG 2>&1
git add deliver/batch-$N >> $LOG 2>&1
git -c user.name="mmajjd926-netizen" -c user.email="mmajjd926-netizen@users.noreply.github.com" commit -qm "Batch $N deliverables" >> $LOG 2>&1
git -c credential.helper= push -q "https://mmajjd926-netizen:$(cat /root/claude-autonomy/secrets/github_token_classic)@github.com/mmajjd926-netizen/tess-mdwarf-transit-scan.git" main >> $LOG 2>&1
cd ../taskmarket
timeout 300 npx taskmarket --network tempo task submit $TASK --file ../tess/deliver/batch-$N/candidates.jsonl >> ../tess/$LOG 2>&1
echo "== finish batch $N end $(date -u)" >> ../tess/$LOG
echo "- $(date -u +%FT%TZ) TESS batch $N finished+submitted (see workspace/money/tess/out/finish-$N.log)" >> /root/claude-autonomy/state/wake_reason.md
