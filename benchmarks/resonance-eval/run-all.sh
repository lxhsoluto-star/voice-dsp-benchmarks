#!/bin/sh
# Run run.ts for every variant in parallel, then analyze.ts. Usage: sh benchmarks/resonance-eval/run-all.sh <work> [ceiling=5500]
set -e
W="$1"; C="${2:-5500}"
for v in clean noise15 pink15 hs+6 hs-6 ls+6 ls-6 tel r48 r441 resynth pitch+4 pitch-4 formant1.1 formant0.9 speed1.1 speed0.9 noise25 noise35; do
  npx vite-node benchmarks/resonance-eval/run.ts "$W" "$v" "$C" &
done
wait
npx vite-node benchmarks/resonance-eval/analyze.ts "$W" "$C"
