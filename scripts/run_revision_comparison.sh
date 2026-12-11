#!/usr/bin/env bash
# Builds and runs the three revision-comparison benchmarks on one GPU and plots the results.
#
# Usage: scripts/run_revision_comparison.sh [device ordinal]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="$PROJECT_DIR/build"
RESULTS_DIR="$PROJECT_DIR/results"
DEVICE="${1:-0}"

cd "$PROJECT_DIR"

variants=(baseline current gbbf)
meson compile -C "$BUILD_DIR" "${variants[@]/#/revision-comparison-}"

mkdir -p "$RESULTS_DIR"
for variant in "${variants[@]}"; do
    "$BUILD_DIR/benchmarks/revision-comparison-$variant" --devices "$DEVICE" \
        --stopping-criterion entropy \
        --json "$RESULTS_DIR/benchmark_revision_comparison_$variant.json"
done

wrap_revision() {
    sed -n 's/^revision = //p' "subprojects/$1.wrap" | cut -c1-7
}

"$SCRIPT_DIR/plot_revision_comparison.py" \
    --baseline-revision "$(wrap_revision cuckoogpu-baseline)" \
    --current-revision "$(git rev-parse --short HEAD)" \
    --cuco-revision "$(wrap_revision cuco)"
