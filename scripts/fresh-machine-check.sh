#!/usr/bin/env bash
# Prove that a brand-new user can go from a source checkout to a running Studio on a clean OS image.
#
#   scripts/fresh-machine-check.sh [--image ubuntu:24.04] [--source DIR] [--keep]
#                                  [--stack qwen --gpu wsl --brief "..." --output DIR]
#
# For each run it starts a throwaway container from a stock distribution image, installs only what a
# typical developer machine already has (git, curl, sudo, the distro's own python3), copies the working
# tree in as a normal sudo-capable user, and then follows the README: `./run.sh`. It times every step,
# checks that Studio answers, creates the offline tutorial through the real browser form, restarts, and
# requires the second start to be fast. Exit status is non-zero if any step fails, so CI can gate on it.
#
# --stack qwen additionally runs the documented full local install (reviewer model, ComfyUI, image and 3D models,
# pinned Blender), starts every service, and then runs `text2model-forge make --autonomy 3` on the brief, timing each
# step: the whole "clone to finished asset" promise. --gpu wsl passes a WSL2 GPU through (/dev/dxg). That path
# downloads tens of gigabytes; budget an hour or more.
#
# Requires Docker. It never touches your working tree and removes its container unless --keep is given.
set -uo pipefail

IMAGE="ubuntu:24.04"
SOURCE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KEEP=0
STACK="core"
GPU="none"
BRIEF="A sturdy wooden storage crate with iron corner brackets and two rope handles, for a game."
OUTPUT=""
INSTALL_LIMIT="${INSTALL_LIMIT:-7200}"
MAKE_LIMIT="${MAKE_LIMIT:-3600}"
FIRST_RUN_LIMIT="${FIRST_RUN_LIMIT:-900}"
SECOND_RUN_LIMIT="${SECOND_RUN_LIMIT:-60}"

while [ $# -gt 0 ]; do
    case "$1" in
        --image) IMAGE="$2"; shift 2 ;;
        --source) SOURCE="$(cd "$2" && pwd)"; shift 2 ;;
        --keep) KEEP=1; shift ;;
        --stack) STACK="$2"; shift 2 ;;
        --gpu) GPU="$2"; shift 2 ;;
        --brief) BRIEF="$2"; shift 2 ;;
        --output) OUTPUT="$(mkdir -p "$2" && cd "$2" && pwd)"; shift 2 ;;
        -h|--help) sed -n '2,20p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

command -v docker >/dev/null 2>&1 || { echo "Docker is required." >&2; exit 2; }
NAME="t2mf-fresh-$(echo "$IMAGE" | tr -c 'a-zA-Z0-9' '-')-$$"
RESULTS=()
FAILED=0
HOME_DIR=/home/newuser
CHECKOUT="$HOME_DIR/text2model-forge"

now() { date +%s; }
record() {  # step seconds status note
    RESULTS+=("$(printf '%-34s %6ss  %-5s %s' "$1" "$2" "$3" "${4:-}")")
    [ "$3" = ok ] || FAILED=1
    echo "[$(date +%T)] $1: $3 (${2}s) ${4:-}"
}
step() {  # step cmd...
    local label=$1 t0 rc; shift
    t0=$(now); "$@"; rc=$?
    record "$label" "$(( $(now) - t0 ))" "$([ $rc -eq 0 ] && echo ok || echo FAIL)" "$([ $rc -eq 0 ] || echo "exit $rc")"
    return $rc
}
cleanup() { [ "$KEEP" -eq 1 ] && echo "Container kept: $NAME" || docker rm -f "$NAME" >/dev/null 2>&1; }
trap cleanup EXIT

as_user() { docker exec -u newuser -w "$HOME_DIR" "$NAME" bash -lc "$*"; }
studio_up() { docker exec "$NAME" bash -c "curl -fsS --max-time 2 -o /dev/null http://127.0.0.1:8766/doctor" >/dev/null 2>&1; }

prepare_machine() {
    local gpu_args=()
    if [ "$GPU" = wsl ]; then
        gpu_args=(--device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro
                  -e LD_LIBRARY_PATH=/usr/lib/wsl/lib
                  -e PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/wsl/lib)
    fi
    docker run -d --name "$NAME" "${gpu_args[@]}" "$IMAGE" sleep infinity >/dev/null || return 1
    case "$IMAGE" in
        fedora*|rockylinux*|almalinux*)
            docker exec "$NAME" bash -c 'dnf install -y -q git curl sudo python3 tar gzip procps-ng >/dev/null' || return 1 ;;
        *)
            docker exec "$NAME" bash -c '
                export DEBIAN_FRONTEND=noninteractive
                apt-get update -qq && apt-get install -y -qq git ca-certificates curl sudo python3 tar procps >/dev/null' || return 1 ;;
    esac
    docker exec "$NAME" bash -c '
        useradd -m -s /bin/bash newuser &&
        echo "newuser ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/newuser'
}

copy_source() {
    docker exec "$NAME" mkdir -p "$CHECKOUT" || return 1
    tar -C "$SOURCE" \
        --exclude=.git --exclude=.venv --exclude=runtime --exclude=.setup --exclude=__pycache__ \
        --exclude=.pytest_cache --exclude=.ruff_cache --exclude=config.local.toml --exclude='*.log' \
        -cf - . | docker exec -i "$NAME" tar -xf - -C "$CHECKOUT" || return 1
    docker exec "$NAME" chown -R newuser:newuser "$HOME_DIR"
}

wait_for_studio() {  # seconds logfile -> 0 up, 1 timeout, 2 launcher exited
    local limit=$1 log=$2 i
    for ((i = 0; i < limit; i++)); do
        studio_up && return 0
        if [ "$i" -gt 8 ] && ! docker exec "$NAME" pgrep -f 'text2model-forge.sh|text2model_forge studio|run.sh' >/dev/null 2>&1; then
            echo "--- launcher exited before Studio answered; last log lines:"; docker exec "$NAME" tail -n 25 "$log"
            return 2
        fi
        sleep 1
    done
    docker exec "$NAME" tail -n 25 "$log"
    return 1
}

start_studio() {  # limit label logfile
    local limit=$1 label=$2 log=$3 t0 rc
    t0=$(now)
    docker exec -d -u newuser -w "$CHECKOUT" "$NAME" bash -lc "./run.sh --no-browser > $log 2>&1"
    wait_for_studio "$limit" "$log"; rc=$?
    record "$label" "$(( $(now) - t0 ))" "$([ $rc -eq 0 ] && echo ok || echo FAIL)" "$([ $rc -eq 0 ] || echo "see log: $log")"
    return $rc
}

create_tutorial() {
    local out
    out=$(as_user '
        jar=$(mktemp); page=$(curl -fsS -c "$jar" http://127.0.0.1:8766/)
        tok=$(printf "%s" "$page" | grep -o "name=csrf value=\"[^\"]*\"" | head -1 | sed "s/.*value=\"//; s/\"$//")
        curl -s -b "$jar" -o /dev/null -w "%{http_code} %{redirect_url}" -X POST --data-urlencode "csrf=$tok" http://127.0.0.1:8766/demo')
    echo "tutorial POST -> $out"
    case "$out" in "303 http://127.0.0.1:8766/run/tutorial-"*) return 0 ;; *) return 1 ;; esac
}

wait_for_url() {  # url seconds label
    local url=$1 limit=$2 i
    for ((i = 0; i < limit; i++)); do
        docker exec "$NAME" bash -c "curl -fsS --max-time 3 -o /dev/null '$url'" >/dev/null 2>&1 && return 0
        sleep 2
    done
    return 1
}

full_stack() {
    # The documented non-interactive full install, then every service up, then a real asset.
    local t0
    t0=$(now)
    docker exec -u newuser -w "$CHECKOUT" "$NAME" bash -lc         "export PATH=\$PATH:/usr/lib/wsl/lib LD_LIBRARY_PATH=/usr/lib/wsl/lib; timeout $INSTALL_LIMIT ./run.sh install --ai-stack qwen --accept-sdxl-license --accept-hunyuan-license --non-interactive --no-browser > $HOME_DIR/install.log 2>&1"
    local rc=$?
    record "full local AI install" "$(( $(now) - t0 ))" "$([ $rc -eq 0 ] && echo ok || echo FAIL)" "$([ $rc -eq 0 ] || echo "exit $rc, see install.log")"
    docker exec "$NAME" bash -c "tail -n 25 $HOME_DIR/install.log; du -sh $CHECKOUT/runtime/ComfyUI/models $HOME_DIR/.ollama /usr/share/ollama 2>/dev/null"
    [ $rc -eq 0 ] || return 1

    docker exec "$NAME" bash -c 'pkill -f "text2model_forge studio" || true'
    t0=$(now)
    docker exec -d -u newuser -w "$CHECKOUT" "$NAME" bash -lc         "export PATH=\$PATH:/usr/lib/wsl/lib LD_LIBRARY_PATH=/usr/lib/wsl/lib; ./run.sh --ai-stack qwen --no-browser > $HOME_DIR/services.log 2>&1"
    if wait_for_studio 600 "$HOME_DIR/services.log" && wait_for_url http://127.0.0.1:8188/system_stats 300 && wait_for_url http://127.0.0.1:11434/api/tags 60; then
        record "start Studio, ComfyUI and the reviewer" "$(( $(now) - t0 ))" ok
    else
        record "start Studio, ComfyUI and the reviewer" "$(( $(now) - t0 ))" FAIL "see services.log"
        docker exec "$NAME" bash -c "tail -n 40 $HOME_DIR/services.log; tail -n 20 $CHECKOUT/runtime/logs/*.log"
        return 1
    fi
    docker exec "$NAME" bash -c 'nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>&1 | head -2; curl -s http://127.0.0.1:8188/system_stats | head -c 300; echo'

    t0=$(now)
    docker exec -u newuser -w "$CHECKOUT" "$NAME" bash -lc         "export LD_LIBRARY_PATH=/usr/lib/wsl/lib; timeout $MAKE_LIMIT .venv/bin/python -m text2model_forge make \"$BRIEF\" --autonomy 3 --use 'Game-ready asset' --out $HOME_DIR/asset --no-prompt > $HOME_DIR/make.log 2>&1"
    rc=$?
    record "brief to finished asset (autopilot)" "$(( $(now) - t0 ))" "$([ $rc -eq 0 ] && echo ok || echo FAIL)" "exit $rc"
    docker exec "$NAME" bash -c "tail -n 30 $HOME_DIR/make.log; ls -la $HOME_DIR/asset 2>/dev/null; cat $HOME_DIR/asset/manifest.json 2>/dev/null | head -c 1500"
    if [ -n "$OUTPUT" ]; then
        docker cp "$NAME:$HOME_DIR/asset" "$OUTPUT/asset" 2>/dev/null
        docker cp "$NAME:$HOME_DIR/make.log" "$OUTPUT/make.log" 2>/dev/null
        docker cp "$NAME:$HOME_DIR/install.log" "$OUTPUT/install.log" 2>/dev/null
        docker cp "$NAME:$HOME_DIR/Text2ModelForgeRuns" "$OUTPUT/runs" 2>/dev/null
    fi
    return $rc
}

echo "== fresh-machine check: $IMAGE, stack $STACK, source $SOURCE =="
step "prepare stock machine" prepare_machine || { printf '%s\n' "${RESULTS[@]}"; exit 1; }
step "copy checkout" copy_source || { printf '%s\n' "${RESULTS[@]}"; exit 1; }

if start_studio "$FIRST_RUN_LIMIT" "first ./run.sh to Studio ready" "$HOME_DIR/run1.log"; then
    step "offline tutorial via browser form" create_tutorial
    docker exec "$NAME" bash -c 'pkill -f "text2model_forge studio" || true'
    sleep 2
    start_studio "$SECOND_RUN_LIMIT" "second ./run.sh to Studio ready" "$HOME_DIR/run2.log"
    if [ "$STACK" = qwen ]; then
        docker exec "$NAME" bash -c 'pkill -f "text2model_forge studio" || true'
        full_stack
    fi
else
    echo "(skipping later steps: the first run did not reach Studio)"
fi

echo
echo "== summary: $IMAGE =="
printf '%s\n' "${RESULTS[@]}"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    {
        echo "### Fresh-machine check: \`$IMAGE\`"
        echo '```'; printf '%s\n' "${RESULTS[@]}"; echo '```'
    } >> "$GITHUB_STEP_SUMMARY"
fi
exit "$FAILED"
