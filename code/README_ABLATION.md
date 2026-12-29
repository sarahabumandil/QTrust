# ARL + Bi-Directional Cross-Attention (CREMA-D)

Based on https://github.com/shicaiwei123/ICCV2025-ARL (see LICENSE and README.md).

Changes: `cross_attn` / `cross_attn_tokens` fusion, `--no_arl`, macro-F1 logging,
full test set evaluated (`drop_last=False`), 15-run ablation script.

Run on a GPU with `run_colab.ipynb`, or locally: `python prepare_crema.py <CREMA-D>` then `bash cramed_arl.sh`.

Status: code smoke-tested on CPU with synthetic data. No CREMA-D training results yet.
