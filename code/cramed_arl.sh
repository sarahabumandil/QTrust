#!/bin/bash
# CREMA-D ablation: 5 configurations x 3 seeds. Finished runs are skipped.
set -e
GPU=${GPU:-0}
for seed in 0 1 2; do
  for cfg in concat:noarl cross_attn_tokens:noarl concat:arl cross_attn:arl cross_attn_tokens:arl; do
    fusion=${cfg%:*}; mode=${cfg#*:}
    out=./results/cramed/${mode}_${fusion}_seed${seed}
    [ -f $out/done ] && continue
    flag=""; [ $mode = noarl ] && flag="--no_arl"
    python main_arl_variance.py --train --dataset CREMAD --modality full --modulation Normal \
      --gamma 4.0 --T 8.0 --gpu_ids $GPU --random_seed $seed --fusion_method $fusion $flag \
      --ckpt_path $out --num_workers ${NW:-4}
    touch $out/done
  done
done
python summarize_ablation.py
