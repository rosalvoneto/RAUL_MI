#!/usr/bin/env bash
# Compat: Graph A (pretrained) Dopamine fold1
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
exec ./scripts/run_one.sh --dataset dopamine --fold 1 --protocol graph_a
