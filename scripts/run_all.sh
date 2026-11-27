#!/bin/sh
set -e
cd "$(dirname "$0")/.."
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
python3 -m imitate.ablate --root data --suite variants --episodes 300 --epochs 60 --eval_eps 100
python3 -m imitate.ablate --root data --suite diversity --episodes 300 --epochs 100 --eval_eps 100
python3 -m imitate.ablate --root data --suite contact --episodes 300 --epochs 100 --eval_eps 100
python3 -m imitate.kf_study --aligned data/aligned/base
CK="data/ckpt/div_diverse_single.pt data/ckpt/div_diverse_chunk.pt data/ckpt/div_diverse_diffusion.pt data/ckpt/div_clean_single.pt data/ckpt/div_clean_chunk.pt data/ckpt/div_clean_diffusion.pt"
python3 -m imitate.evalstudy rollouts --ckpts $CK --n 2000 --out data/study/rollouts.json
python3 -m imitate.evalstudy sampling --rollouts data/study/rollouts.json --out data/study/sampling.json
python3 -m imitate.evalstudy offline --ckpts $CK --data data/lerobot/div_diverse --rollouts data/study/rollouts.json --out data/study/offline.json
