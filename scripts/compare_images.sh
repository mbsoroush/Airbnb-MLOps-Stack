#!/usr/bin/env bash
# Build the optimized and the naive API image and print their sizes side by side.
# Usage: scripts/compare_images.sh   (or: make images)
set -euo pipefail
cd "$(dirname "$0")/.."

echo "Building the optimized image (Dockerfile.api, multi-stage) ..."
docker build -f Dockerfile.api -t airbnb-api:optimized .
echo "Building the naive image (Dockerfile.api.naive) ..."
docker build -f Dockerfile.api.naive -t airbnb-api:naive .

size_mb() {
  docker image inspect -f '{{.Size}}' "$1" | awk '{printf "%.0f", $1 / 1000000}'
}

optimized=$(size_mb airbnb-api:optimized)
naive=$(size_mb airbnb-api:naive)

printf '\n%-24s %12s\n' "Image" "Size (MB)"
printf '%-24s %12s\n' "airbnb-api:optimized" "$optimized"
printf '%-24s %12s\n' "airbnb-api:naive" "$naive"
awk -v o="$optimized" -v n="$naive" 'BEGIN { printf "\nThe naive image is %.1f times larger.\n", n / o }'
echo
docker images airbnb-api
