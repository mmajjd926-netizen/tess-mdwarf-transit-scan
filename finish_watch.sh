#!/bin/bash
# waits for "batch N done" in out/runall.log and runs finish.sh once per batch (2,3,4)
cd /root/claude-autonomy/workspace/money/tess
declare -A TASK=( [2]=0xb742870fa7918d73f2aa6021270e293a400283d87dc85f1ba9da4631277dc563
                  [3]=0xb3ddeeffbe6487e660dbd2f8eac86ff29e1acd241563d72a578806bcd37a779f
                  [4]=0x57e43f4ef93bbcf41d8bbff48849378beec8b320f40a599465a63b89d032e55b )
while true; do
  left=0
  for b in 2 3 4; do
    [ -f out/finished-$b ] && continue
    left=1
    if grep -q "batch $b done" out/runall.log; then
      touch out/finished-$b
      ./finish.sh $b ${TASK[$b]}
    fi
  done
  [ $left = 0 ] && exit 0
  sleep 300
done
