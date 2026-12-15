#!/bin/bash
# Launch all training runs in parallel (one process each).
cd "$(dirname "$0")" && . .venv/bin/activate
for s in 0 1 2 3 4; do
  for v in raw norm raw_feat norm_feat; do
    nohup python -W ignore ev_train.py --variant $v --seed $s --episodes 1000 > logs/${v}_multi_s$s.log 2>&1 &
  done
  for v in raw norm_feat; do
    nohup python -W ignore ev_train.py --variant $v --seed $s --days single --episodes 1000 > logs/${v}_single_s$s.log 2>&1 &
  done
done
