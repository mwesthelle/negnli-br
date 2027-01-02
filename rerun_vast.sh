#!/usr/bin/env bash
# Rerun the NegNLI-BR extraction on one vast.ai GPU, with a hard cost cap.
#   ./rerun.sh check | offers | rent [OFFER_ID] | start | watch | status | destroy
# Settings come from config.sh next to this file. State lives in ./state.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
HERE=$PWD; mkdir -p state
. ./config.sh   # REPO, CSV, OUT, CAP_USD (and VAST_API_KEY / HF_TOKEN via ENV_FILE)
                # Optional: BRANCH, and EXTRA_ARGS for main.py (e.g. --zero-shot)
set -a; . "$ENV_FILE"; set +a
VAST_API_KEY="${VAST_API_KEY:-${VASTAI_API_KEY:-${VAST_AI_API_KEY:-}}}"
HF_TOKEN="${HF_TOKEN:-${HUGGINGFACE_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}}"
export VAST_API_KEY HF_TOKEN
BRANCH="${BRANCH:-origin/claude/faster-extraction}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
GB=760            # model downloads, all 26 models
DISK=350
WS="${WS:-/workspace}"   # folder on the instance
KEY=$HOME/.ssh/vast_ai_ed25519
# The riskiest sizes and architectures come right after one tiny model
MODELS="google/gemma-3-1b-pt Qwen/Qwen3-8B-Base Qwen/Qwen3-30B-A3B allenai/OLMo-2-0325-32B-Instruct
google/gemma-3-27b-it google/gemma-3-1b-it Qwen/Qwen3-30B-A3B-Base google/gemma-3-4b-pt google/gemma-3-27b-pt
google/gemma-3-4b-it Qwen/Qwen3-14B-Base Qwen/Qwen3-1.7B-Base Qwen/Qwen3-14B Qwen/Qwen3-1.7B Qwen/Qwen3-8B
google/gemma-3-12b-pt google/gemma-3-12b-it allenai/OLMo-2-0425-1B allenai/OLMo-2-1124-13B allenai/OLMo-2-0425-1B-SFT
allenai/OLMo-2-1124-13B-Instruct allenai/OLMo-2-1124-7B-Instruct allenai/OLMo-2-1124-7B TucanoBR/Tucano-2b4
allenai/OLMo-2-0325-32B TucanoBR/Tucano-2b4-Instruct"

die() { echo "ERROR: $*" >&2; exit 1; }
id() { cat state/id 2>/dev/null; }
info() { vastai show instances --raw > state/instances.json 2>/dev/null; jq -r ".[] | select(.id==$(id)) | $1" state/instances.json; }
remote() { ssh -n "${SSH[@]}" "root@$(cat state/host)" "$@"; }
sshopts() { SSH=(-o IdentitiesOnly=yes -i "$KEY" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 -o ServerAliveInterval=20 -p "$(cat state/port 2>/dev/null)"); }
sshopts

check() {
  for c in vastai jq ssh rsync git python3; do command -v $c >/dev/null || die "$c is not installed"; done
  [[ -n "$VAST_API_KEY" ]] || die "no vast.ai key in the .env file"
  [[ -n "$HF_TOKEN" ]] || die "no Hugging Face token in the .env file"
  [[ -f "$CSV" ]] || die "dataset not found: $CSV"
  [[ $(python3 -c 'import csv,sys;print(sum(1 for _ in csv.DictReader(open(sys.argv[1],encoding="utf8"))))' "$CSV") == 9350 ]] || die "dataset does not have 9,350 rows"
  git -C "$REPO" fetch -q origin "${BRANCH#origin/}" || die "cannot fetch the branch"
  git -C "$REPO" rev-parse -q --verify $BRANCH >/dev/null || die "branch missing"
  vastai show user --raw | jq -r '"vast.ai credit: $\(.credit)"' || die "the vast.ai key does not work"
  for m in $MODELS; do
    code=$(printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN" | curl -s -L -o /dev/null -w '%{http_code}' -K - "https://huggingface.co/$m/resolve/main/config.json")
    [[ $code == 200 ]] || { echo "NO ACCESS ($code): $m"; bad=1; }
  done
  [[ -z "${bad:-}" ]] && echo "All 26 models are reachable with this token."
  echo "Running instances on the account (not ours, leave them alone):"; vastai show instances --raw | jq -r '.[] | "\(.id) \(.gpu_name) \(.actual_status)"'
  [[ -z "${bad:-}" ]]
}

offers() {
  # gpu_ram is GB here; H100s report slightly less than 80
  vastai search offers "gpu_ram>=79 num_gpus=1 rentable=true verified=true reliability>0.98 inet_down>=1500 disk_space>=$DISK cuda_max_good>=13.0" --storage $DISK -o dph --raw > state/offers.json || die "search failed"
  python3 - <<PY
import json
speed={"A100":1.0,"H100":2.7,"H200":2.9,"6000":1.6}   # rough, relative to an A100
rows=[]
for o in json.load(open("state/offers.json")):
    s=next((v for k,v in speed.items() if k in o["gpu_name"]),None)
    if not s: continue
    dl=$GB*8000/max(o["inet_down"]*0.6,1)/3600          # 60% of the advertised rate
    hours=0.4+max(4.0/s,dl)+0.25*min(4.0/s,dl)
    traffic=$GB*(o.get("inet_down_cost") or 0)
    rows.append((hours*o["dph_total"]+traffic,hours,traffic,o))
rows.sort(key=lambda r:r[0])
print("est_total est_h traffic  \$/h   id  gpu  down_mbps  reliability")
for c,h,t,o in rows[:8]:
    print(f"\${c:6.2f} {h:5.1f} \${t:5.2f} {o['dph_total']:.3f} {o['id']} {o['gpu_name']} {o['inet_down']:.0f} {o['reliability2'] if 'reliability2' in o else o.get('reliability'):.3f}")
json.dump([dict(id=o["id"],dph=o["dph_total"],traffic=t,total=c,gpu=o["gpu_name"]) for c,h,t,o in rows],open("state/ranked.json","w"))
PY
}

rent() {
  [[ -z "$(id)" ]] || die "already have instance $(id)"
  offers; local pick
  pick=$(jq -c --arg id "${1:-}" '[.[] | select($id=="" or (.id|tostring)==$id)][0] // empty' state/ranked.json)
  [[ -n "$pick" ]] || die "no matching offer"
  jq -e ".total < $CAP_USD*0.85" <<<"$pick" >/dev/null || die "estimate is too close to the cap: $pick"
  [[ -f $KEY ]] || ssh-keygen -q -t ed25519 -f "$KEY" -N "" -C vast-ai-automation
  ssh-keygen -y -f "$KEY" -P "" >/dev/null 2>&1 || die "$KEY has a passphrase"
  vastai show ssh-keys --raw | grep -qF "$(cut -d' ' -f2 "$KEY.pub")" || vastai create ssh-key "$(cat "$KEY.pub")" >/dev/null
  # Hours the cap allows, after traffic and a $1 margin
  jq -r "((($CAP_USD-1-.traffic)/.dph)*3600)|floor" <<<"$pick" > state/max_s
  echo "$pick" > state/pick.json
  vastai create instance "$(jq -r .id <<<"$pick")" --image python:3.13-bookworm --disk $DISK --ssh --direct \
    --onstart-cmd 'env >> /etc/environment' --raw > state/create.json || die "create failed: $(cat state/create.json)"
  date +%s > state/t0
  jq -r '.new_contract // empty' state/create.json > state/id
  [[ -s state/id ]] || { rm -f state/id; die "no instance id: $(cat state/create.json). Check vastai show instances"; }
  echo "Rented $(id): $pick. Hard stop after $(( $(cat state/max_s)/60 )) minutes."
}

start() {
  [[ -n "$(id)" ]] || die "rent first"
  echo "Waiting for the instance and SSH..."
  for _ in $(seq 90); do [[ "$(info .actual_status)" == running ]] && break; sleep 10; done
  info .ssh_host > state/host; info .ssh_port > state/port; sshopts
  for _ in $(seq 60); do remote true 2>/dev/null && up=1 && break; sleep 10; done
  [[ -n "${up:-}" ]] || die "SSH never came up. Run ./rerun.sh destroy"
  rm -rf state/up; mkdir -p state/up/code
  git -C "$REPO" archive $BRANCH | tar -x -C state/up/code
  cp "$CSV" state/up/data.csv
  echo "$MODELS" | tr '\n' ' ' > state/up/models
  echo "$EXTRA_ARGS" > state/up/extra_args
  cat > state/up/job.sh <<'J'
#!/usr/bin/env bash
WS=$(cd "$(dirname "$0")" && pwd); cd "$WS/code" && . $WS/.env.sh
export HF_XET_HIGH_PERFORMANCE=1 PYTHONUNBUFFERED=1
pip install -q uv && uv sync --frozen --no-dev || exit 90
uv run --no-sync python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())" || exit 91
# --resume makes the second try redo only the models that failed
for _ in 1 2; do
  uv run --no-sync python main.py --cache-dir $WS/cache --output-dir $WS/out \
    --dataset-file $WS/data.csv --batch-size 256 --resume $(cat $WS/extra_args) --models $(cat $WS/models) && exit 0
done
exit 1
J
  cat > state/up/watchdog.sh <<'J'
#!/usr/bin/env bash
# Last resort if the Mac is offline: this instance destroys itself
set -a; . <( (tr '\0' '\n' < /proc/1/environ; cat /etc/environment) 2>/dev/null | grep '^CONTAINER_' | sort -u); set +a
pip install -q vastai
echo "watchdog armed for $1 s, id ${CONTAINER_ID:-MISSING}, key ${CONTAINER_API_KEY:+present}"
sleep "$1"
while :; do vastai destroy instance "$CONTAINER_ID" -y --api-key "$CONTAINER_API_KEY"; sleep 60; done
J
  tar -C state/up -czf - . | ssh "${SSH[@]}" "root@$(cat state/host)" "mkdir -p $WS/out && tar -xzf - -C $WS" || die "upload failed"
  printf 'export HF_TOKEN=%q\n' "$HF_TOKEN" | ssh "${SSH[@]}" "root@$(cat state/host)" "umask 077; cat > $WS/.env.sh" || die "token upload failed"
  # The watchdog gets 15 minutes more than the local hard stop
  local left=$(( $(cat state/t0) + $(cat state/max_s) + 900 - $(date +%s) ))
  remote "command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync) >/dev/null 2>&1; cd $WS; rm -f job.done
    setsid nohup bash watchdog.sh $left > watchdog.log 2>&1 < /dev/null &
    setsid nohup sh -c 'bash job.sh > job.log 2>&1; echo \$? > job.done' > /dev/null 2>&1 < /dev/null & sleep 1; echo launched" || die "launch failed"
  sleep 45; remote "cat $WS/watchdog.log"
}

sync_out() {
  mkdir -p "$OUT"
  rsync -a --exclude '*.partial' -e "ssh ${SSH[*]}" "root@$(cat state/host):$WS/out/" "$OUT/" &&
  rsync -a -e "ssh ${SSH[*]}" "root@$(cat state/host):$WS/job.log" "$HERE/job.log"
}

status() {
  local s=$(( $(date +%s) - $(cat state/t0) ))
  jq -r "\"elapsed $((s/60)) min, about \$\($s/3600*.dph*100|round/100) in rent, up to \$\(.traffic*100|round/100) in traffic\"" state/pick.json
  echo "models finished and copied: $(find "$OUT" -name "logits_non_important_negation_*.safetensors" 2>/dev/null | wc -l | tr -d ' ') of 26"
  [[ -f job.log ]] && tr '\r' '\n' < job.log | grep -E "FAILED|Failed models|Out of memory|complete|Error" | tail -5
  ls -ltr "$OUT"/logits_non_important_negation_* "$OUT"/zero-shot/logits_non_important_negation_* 2>/dev/null | tail -4
}

watch() {   # copies results every 2 minutes and destroys on finish or at the hard stop
  [[ -n "$(id)" ]] || die "no instance to watch"
  while :; do
    sync_out; local code; code=$(remote "cat $WS/job.done 2>/dev/null")
    if [[ -n "$code" ]]; then
      echo "job exited $code"
      # Destroy only after a full copy; otherwise keep trying until the hard stop
      if sync_out; then
        destroy && echo "$code" > state/finished
        status; return
      fi
      echo "copy failed, trying again"
    fi
    if (( $(date +%s) - $(cat state/t0) > $(cat state/max_s) )); then
      echo "HARD STOP: cost cap reached"; sync_out; destroy; echo cap > state/finished; status; return
    fi
    status > state/status.txt 2>&1; sleep 120
  done
}

destroy() {
  local i; i=$(id); [[ -n "$i" ]] || { echo "nothing to destroy"; return; }
  for _ in 1 2 3 4 5; do
    vastai destroy instance "$i" -y
    sleep 5; vastai show instances --raw > state/after.json && jq -e "all(.[]; .id != $i)" state/after.json >/dev/null && { mv state/id state/id.destroyed; echo "instance $i is gone"; return; }
  done
  echo "WARNING: instance $i may still be billing: https://cloud.vast.ai/instances/" >&2; return 1
}
cmd=${1:-status}; shift || true; "$cmd" "$@"
