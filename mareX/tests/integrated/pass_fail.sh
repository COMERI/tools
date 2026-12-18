#!/bin/sh
#------------------------------------------------------------------------
#  Copyright 2026 COMERI.
#  This software is released under the license detailed
#  in the file, LICENSE, which is located in the top-level MareX
#  directory structure
#------------------------------------------------------------------------

# Runs MareX on an input file and compares the "Mean System Norm" of every
# step in its log with a gold file; the first step that differs by more than
# the absolute tolerance fails the test, as in Mare-Nalu. The run's norms are kept in
# <name>.norm: copy that file over the gold file to accept a new result.
#
# usage: pass_fail.sh <mpiexec> <np flag> <np> <mare> <input> <name> <gold> <tol>

mpiexec=$1
npFlag=$2
np=$3
mare=$4
input=$5
name=$6
gold=$7
tol=$8

"$mpiexec" "$npFlag" "$np" "$mare" -i "$input" -o "$name.log"
status=$?

# norm, step, time
grep "^Mean System Norm:" "$name.log" | awk '{print $4, $5, $6}' > "$name.norm"

awk -v tol="$tol" '
  NR == FNR { gold[FNR] = $1; numGold = FNR; next }
  { norm[FNR] = $1; numRun = FNR }
  END {
    maxDiff = 0.0
    for (k = 1; k <= numGold; ++k) {
      if (k > numRun) {
        printf "FAIL: step %d missing from the run\n", k
        exit 1
      }
      g = gold[k]; r = norm[k]
      diff = r - g; if (diff < 0) diff = -diff
      if (diff > maxDiff) maxDiff = diff
      if (diff > tol) {
        printf "FAIL: step %d norm %.16e, gold %.16e, diff %.3e > %s\n", k, r, g, diff, tol
        exit 1
      }
    }
    printf "PASS: %d steps, max diff %.3e (tolerance %s)\n", numGold, maxDiff, tol
  }' "$gold" "$name.norm" || exit 1

if [ $status -ne 0 ]; then
  echo "FAIL: mare exited with status $status"
  exit 1
fi
