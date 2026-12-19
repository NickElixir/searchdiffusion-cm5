#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
[[ -d lib && -d weights ]] || { echo 'Missing local dependencies or model weights' >&2; exit 1; }
docker build --network none --pull=false -t searchdiffusion-bridge:rc2-640 bridge
docker build --network none --pull=false -t searchdiffusion-orin:rc2-640 .
