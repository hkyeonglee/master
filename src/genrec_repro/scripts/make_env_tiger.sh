#!/bin/bash
# Isolated LETTER-TIGER environment (no system / user site-packages).
# Why not .venv-letter-rec: it pins transformers 4.37.2 but inherits ~/.local packages (accelerate 1.13, peft 0.19,
# datasets 4.8) that are incompatible with transformers 4.37 Trainer (Accelerator(dispatch_batches=...) TypeError,
# EncoderDecoderCache / huggingface_hub.errors import errors). Versions below are contemporary with transformers 4.37.2
# (Jan 2024); torch matches the other environments (2.6.0+cu124).
set -e
cd "$(dirname "$0")/.."
/usr/bin/python3 -m venv .venv-tiger
P=.venv-tiger/bin/pip
$P install -q --upgrade "pip<25"
$P install -q "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
$P install -q "numpy==1.26.4" "transformers==4.37.2" "tokenizers==0.15.2" "accelerate==0.26.1" \
    "huggingface_hub==0.20.3" "sentencepiece==0.1.99" "protobuf==4.25.3" "safetensors==0.4.2" "tqdm" "pyyaml"
.venv-tiger/bin/python -s -c "import torch, transformers, accelerate, numpy; print(torch.__version__, transformers.__version__, accelerate.__version__, numpy.__version__, torch.cuda.is_available())"
.venv-tiger/bin/pip freeze > env/tiger_freeze.txt
