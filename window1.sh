#!/usr/bin/env bash
set -e
export CUDA_VISIBLE_DEVICES="-1"
export PYTHONPATH="."
cd /c/Computing/RL-autoscaler
python -u -m src.agents.tune_shield --family rand_base --tuning-workload stress --max-minutes 240
python -u -m src.agents.tune_shield --family rand_plus --tuning-workload stress --max-minutes 240
python -u -m src.agents.tune_shield --family rand_base --tuning-workload randomized --max-minutes 240
echo "WINDOW1_DONE"