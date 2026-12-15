#!/usr/bin/env bash
# Read-only preflight for a GlowsAI instance. Run on the HOST as the glows user,
# from the repository root:  bash toy_blocks/glowsai_check.sh
# It installs nothing and changes nothing; it only reports.

ok=0; warn=0; bad=0
pass() { echo "  [ok]   $*"; ok=$((ok+1)); }
note() { echo "  [warn] $*"; warn=$((warn+1)); }
fail() { echo "  [FAIL] $*"; bad=$((bad+1)); }

echo "== user / shell"
[ "$(whoami)" = "glows" ] && pass "user is glows" || note "user is $(whoami); the slides use 'su - glows'"
if [ -z "${CONDA_PREFIX:-}" ]; then
  pass "no conda environment active"
else
  fail "conda env '${CONDA_DEFAULT_ENV:-?}' active: run 'conda deactivate' (repeat until none)"
fi

echo "== GPU and driver"
if command -v nvidia-smi >/dev/null; then
  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
  echo "  $gpu, ${mem} MiB, driver $drv"
  case "$gpu" in
    *A100*|*H100*|*V100*) fail "$gpu has no RT cores: cannot record or roll out (training only)";;
    *4090*|*L40S*|*RTX*) pass "RT-core GPU";;
    *) note "unrecognised GPU; the course supports RTX 4090 and L40S";;
  esac
  [ "${mem:-0}" -ge 16000 ] && pass "VRAM >= 16 GB" || fail "VRAM below 16 GB"
  # Course requirement (upstream 60e3e6e): 580.x, at least 580.65.06; not 570.x or 595.x.
  major=${drv%%.*}
  if [ "$major" = "580" ] && [ "$(printf '%s\n' 580.65.06 "$drv" | sort -V | head -1)" = "580.65.06" ]; then
    pass "driver $drv meets 580.x >= 580.65.06"
  else
    note "driver $drv: the course asks for 580.x >= 580.65.06 (not 570.x/595.x); if Isaac Sim fails, ask the TAs"
  fi
else
  fail "nvidia-smi not found"
fi

echo "== Docker (simulator runs in the course container)"
if command -v docker >/dev/null && docker info >/dev/null 2>&1; then
  pass "docker daemon reachable"
  docker info 2>/dev/null | grep -qi nvidia && pass "NVIDIA runtime registered" \
    || note "NVIDIA runtime not listed; test: docker run --rm --gpus all ubuntu nvidia-smi"
else
  fail "docker missing or daemon not reachable (try 'sudo docker info'; maybe add glows to the docker group)"
fi

echo "== VNC display"
[ -S /tmp/.X11-unix/X1 ] && pass "display :1 exists" || note "no /tmp/.X11-unix/X1; set a VNC password with /opt/TurboVNC/bin/vncpasswd and connect once"
[ -f /home/glows/.Xauthority ] && pass "/home/glows/.Xauthority present" || note "/home/glows/.Xauthority missing; the launch target mounts it"

echo "== general environment tools (host)"
command -v uv >/dev/null && pass "uv $(uv --version 2>/dev/null | awk '{print $2}')" \
  || note "uv missing: curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH=\"\$HOME/.local/bin:\$PATH\""
command -v ffmpeg >/dev/null && pass "ffmpeg present" \
  || note "ffmpeg missing: sudo apt-get update && sudo apt-get install -y ffmpeg"
[ -x .venv/bin/python ] && pass ".venv exists" || note ".venv not installed yet: make install-gen"

echo "== disk"
free_gb=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
[ "${free_gb:-0}" -ge 60 ] && pass "${free_gb} GB free here" || note "only ${free_gb} GB free; image + datasets + checkpoints need roughly 60 GB+"

echo "== repository"
[ -f toy_blocks/env.sh ] && pass "in repository root" || fail "run from the repository root"
git submodule status dependencies/IsaacLab 2>/dev/null | grep -q '^-' \
  && fail "IsaacLab submodule not initialised: git submodule update --init --recursive" \
  || pass "IsaacLab submodule initialised"
git merge-base --is-ancestor 60e3e6e HEAD 2>/dev/null \
  && pass "contains upstream control/seeding fixes (60e3e6e)" \
  || fail "missing upstream fixes: git pull upstream main"

echo
echo "summary: $ok ok, $warn warnings, $bad failures"
[ "$bad" -eq 0 ]
