#!/bin/bash
# usage: worker.sh <id>; pops commands from queue.txt until empty
cd "$(dirname "$0")"
mkdir -p logs
while true; do
  CMD=$(python3 qpop.py queue.txt) || break
  echo "[$(date +%H:%M:%S)] W$1 START $CMD" >> logs/queue.log
  bash -c "$CMD" >> logs/worker$1.out 2>&1
  echo "[$(date +%H:%M:%S)] W$1 END($?) $CMD" >> logs/queue.log
done
echo "[$(date +%H:%M:%S)] W$1 EXIT (queue empty)" >> logs/queue.log
