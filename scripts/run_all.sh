#!/bin/sh
# build sync tool, collect, run ablations
set -e
cd "$(dirname "$0")/.."
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
python3 -m imitate.ablate --root data --episodes 300 --epochs 60 --eval_eps 50
