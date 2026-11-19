#!/bin/bash
# Wait until RunPod has a GPU type in stock: poll the public GraphQL catalog (no API key) every WAIT minutes and exit,
# printing the stock line, as soon as stockStatus is not null in Secure Cloud (or in Community Cloud with COMMUNITY=1).
#   ./runs/full/wait_for_gpu.sh ["NVIDIA RTX 6000 Ada Generation"]      WAIT=5 minutes, MAX_HOURS=72, COUNT=1 GPUs
# The catalog says whether some host has the GPU free; a create can still fail if it is taken first.
gpu=${1:-NVIDIA RTX 6000 Ada Generation}; WAIT=${WAIT:-5}; COUNT=${COUNT:-1}; end=$(( $(date +%s) + ${MAX_HOURS:-72} * 3600 ))
clouds="true"; [ -n "$COMMUNITY" ] && clouds="true false"
probe() {  # secureCloud true|false -> "stockStatus price" or "null null"
  curl -s -m 30 https://api.runpod.io/graphql -H 'Content-Type: application/json' \
    -d "{\"query\":\"query { gpuTypes(input:{id:\\\"$gpu\\\"}) { lowestPrice(input:{gpuCount:$COUNT, secureCloud:$1}) { stockStatus uninterruptablePrice } } }\"}" |
    python3 -c 'import sys, json; p = json.load(sys.stdin)["data"]["gpuTypes"][0]["lowestPrice"]; print(p["stockStatus"] or "null", p["uninterruptablePrice"] or "null")' 2>/dev/null || echo "error error"
}
echo "waiting for $COUNT x $gpu, every $WAIT min, from $(date '+%F %H:%M')"
while [ $(date +%s) -lt $end ]; do
  for c in $clouds; do
    read -r stock price < <(probe $c)
    if [ "$stock" != null ] && [ "$stock" != error ] && [ -n "$stock" ]; then
      echo "IN STOCK $(date '+%F %H:%M'): $gpu, $( [ $c = true ] && echo Secure || echo Community ) Cloud, stock $stock, \$$price/h"
      exit 0
    fi
  done
  echo "$(date +%H:%M) out of stock${stock:+ ($stock)}"
  sleep $(( WAIT * 60 ))
done
echo "gave up after ${MAX_HOURS:-72} h $(date '+%F %H:%M')"; exit 1
