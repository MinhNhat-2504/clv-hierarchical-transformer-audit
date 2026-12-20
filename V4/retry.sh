#!/bin/bash
# usage: retry.sh <log> <command...>   re-runs the command until it exits 0 (max 30 attempts)
log=$1; shift
for i in $(seq 1 30); do
  echo "ATTEMPT $i $(date +%H:%M)" >> "$log"
  CLV_RUN=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$@" >> "$log" 2>&1 && { echo "FINISHED OK" >> "$log"; exit 0; }
  echo "FAILED attempt $i" >> "$log"; sleep 20
done
echo "GAVE UP" >> "$log"; exit 1
