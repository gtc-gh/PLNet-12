#!/usr/bin/env bash
# Reproduce the tables of the paper from the archived predictions in data/predictions/.
set -euo pipefail
cd "$(dirname "$0")/.."
P=data/predictions

echo "########## Table 3: benchmark results (12 actions) ##########"
python evaluation/evaluate.py $P/qwen2.5-vl-7b-instruct.csv $P/qwen2.5-vl-32b-instruct-awq.csv

echo "########## Table 4: prompt / FPS / resolution ablation (9 actions) ##########"
python evaluation/evaluate.py --subset ablation --summary \
  $P/qwen2.5-vl-7b-instruct_simple-prompt.csv \
  $P/qwen2.5-vl-7b-instruct.csv \
  $P/qwen2.5-vl-7b-instruct_res256.csv \
  $P/qwen2.5-vl-7b-instruct_4fps.csv \
  $P/qwen2.5-vl-7b-instruct_8fps.csv

echo "########## Table 5: dataset statistics ##########"
python evaluation/dataset_stats.py
