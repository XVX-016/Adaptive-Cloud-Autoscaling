#!/usr/bin/env bash
set -e
export CUDA_VISIBLE_DEVICES="-1"
export PYTHONPATH="."
cd /c/Computing/RL-autoscaler
python -u -m src.agents.tune_shield --family rand_no_time --tuning-workload stress --max-minutes 240
python -u -m src.agents.tune_shield --family rand_plus --tuning-workload randomized --max-minutes 240
python -u -m src.agents.tune_shield --family rand_no_time --tuning-workload randomized --max-minutes 240
echo "WINDOW2_DONE"