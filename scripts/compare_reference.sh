#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2
out=$(realpath -m "${1:-build/reference}")
mkdir -p "$out"
tmp=$(mktemp -d)
cleanup() {
    for arm in before after; do
        if [[ -d "$tmp/$arm" ]]; then git worktree remove "$tmp/$arm"; fi
    done
    rmdir "$tmp"
}
trap cleanup EXIT
git worktree add -q --detach "$tmp/before" a62930be526f9cc9ae3c51e0442110a216290565
git worktree add -q --detach "$tmp/after" 4940f99aea6cedbf5dd221d49d51763593ee9ace
profile=()
if [[ -n ${REF_PROFILE_CPUS:-} ]]; then profile=(taskset -c "$REF_PROFILE_CPUS"); fi
for arm in before after; do
    ( cd "$tmp/$arm" && "${profile[@]}" python scripts/reference_replay.py "$out/${arm}prof.json" --profile )
done
for seed in {1729..1734}; do
    order=(before after)
    if ((seed % 2 == 0)); then order=(after before); fi
    for arm in "${order[@]}"; do
        ( cd "$tmp/$arm" && python scripts/reference_replay.py "$out/$arm$seed.json" --seed "$seed" )
    done
done
python scripts/compare_reference.py "$out"
