#!/bin/bash
# Run Claude Code on a local model: tools/cc.sh qwen|inkling|qwen-ablated|inkling-ablated|glimmer|mistral [claude args...]
# Starts build/metalmoe_server in the background if it is not already listening, then runs claude.
# -ablated applies the uncensored directional-ablation edit (METALMOE_ABLATE).
# The server keeps running after claude exits (its prompt cache stays warm); stop it with: tools/cc.sh stop
set -euo pipefail
root=$(cd "$(dirname "$(realpath "$0")")/.." && pwd)   # the repo; claude runs in the current directory

mode=${1:-} mtp=
case "$mode" in
  qwen|qwen-ablated)
    name=qwen4 abl=models/uncensored-edit.safetensors vis=models/mmproj-Qwen4-35B-A3B-BF16.gguf
    srv=(./build/metalmoe_server models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
         models/mtp-Qwen4-35B-A3B-Q8_0.gguf -s "$HOME/.cache/metalmoe")
    export METALMOE_EXPERT_CACHE_GB=${METALMOE_EXPERT_CACHE_GB:-auto} ;;   # sized to the memory free at load
  inkling|inkling-ablated)
    name=inkling abl=models/inkling-uncensored-edit.safetensors vis=models/mmproj-Inkling-2-Mini-BF16.gguf
    srv=(./build/metalmoe_server models/Inkling-2-Mini-UD-Q4_K_M.gguf -s "$HOME/.cache/metalmoe-inkling")
    mtp=models/Inkling-2-Mini-mtp.safetensors ;;
  glimmer)
    name=glimmer abl= vis=models/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf
    srv=(./build/metalmoe_server models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf -s "$HOME/.cache/metalmoe-glimmer") ;;
  mistral)   # the experts (48 GB) stay in the file, read through a cache sized at load
    name=mistral abl= vis=models/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
    srv=(./build/metalmoe_server models/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -s "$HOME/.cache/metalmoe-mistral")
    mtp=models/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf ;;
  stop) pkill -f build/metalmoe_server && echo stopped || echo "no server"; exit 0 ;;
  *)    echo "usage: $0 qwen|inkling|qwen-ablated|inkling-ablated|glimmer|mistral|stop [claude args...]" >&2; exit 2 ;;
esac
shift
[ -f "$root/$mtp" ] && srv+=("$mtp")      # the drafter for speculative decoding, optional
[ -f "$root/$vis" ] && srv+=(-v "$vis")   # the image encoder, optional: without it Claude Code's pictures are left out
unset METALMOE_ABLATE
[[ $mode == *-ablated ]] && export METALMOE_ABLATE=$abl
port=8090 ctx=${METALMOE_CTX:-131072}   # a number, or auto: the server picks it from the free memory
pidf="$HOME/.cache/metalmoe-server.pid"   # "<pid> <mode>" of the server this script started
up() { curl -s -o /dev/null -A generic-client "http://127.0.0.1:$port/"; }

# The key: $METALMOE_KEY, else one kept in a private file.
if [ -z "${METALMOE_KEY:-}" ]; then
  kf="$HOME/.config/metalmoe/key"
  [ -f "$kf" ] || { mkdir -p "${kf%/*}"; (umask 077; openssl rand -hex 16 > "$kf"); }
  METALMOE_KEY=$(cat "$kf")
fi
export METALMOE_KEY

# Two servers do not fit in 36 GB (swap, then GPU resets): a running one must be the one this script started
# for the same mode (the ablation is an environment variable, invisible to pgrep).
if pgrep -f build/metalmoe_server > /dev/null; then
  read -r pid m < "$pidf" 2>/dev/null || pid=
  if [ -z "$pid" ] || [ "$m" != "$mode" ] || ! kill -0 "$pid" 2>/dev/null || ! up; then
    echo "another server runs (other model, mode or port): stop it first ($0 stop)" >&2; exit 1
  fi
else
  mkdir -p "$HOME/.cache"
  log="$HOME/.cache/metalmoe-$mode.log"
  (cd "$root" && exec nohup "${srv[@]}" -p $port -c $ctx >> "$log" 2>&1) &
  echo "$! $mode" > "$pidf"
  echo "server starting (log: $log)"
  for _ in $(seq 600); do up && break; kill -0 $! 2>/dev/null || { tail -5 "$log"; exit 1; }; sleep 1; done
  up || { echo "server not up after 10 min" >&2; exit 1; }
fi
# the server's own context: it may have been started with another, or with auto (the key stays out of ps)
c=$(printf 'x-api-key: %s' "$METALMOE_KEY" | curl -s -m 10 -A generic-client -H @- "http://127.0.0.1:$port/" | sed -n 's/.*"n_ctx":\([0-9]*\).*/\1/p')
ctx=${c:-$ctx}
[ "$ctx" != auto ] || { echo "the server did not say its context (an old build? make build/metalmoe_server)" >&2; exit 1; }

ANTHROPIC_BASE_URL=http://127.0.0.1:$port ANTHROPIC_AUTH_TOKEN="$METALMOE_KEY" ANTHROPIC_MODEL=$name \
ANTHROPIC_DEFAULT_HAIKU_MODEL=$name CLAUDE_CODE_MAX_CONTEXT_TOKENS=$ctx CLAUDE_CODE_MAX_OUTPUT_TOKENS=16000 \
API_TIMEOUT_MS=1800000 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 CLAUDE_CODE_AUTO_MODE_SERVER=0 exec claude "$@"
