#!/usr/bin/env bash
# Prepares a candidate's rented GPU machine for Part C. Started by `gpu setup` (or `gpu prepare`) from the
# CodeSignal terminal, under nohup, so it keeps going while the candidate works on Parts A and B.
#
# Steps (finished work is detected and skipped, so rerunning is always safe):
#   1. checks: GPU memory, free disk, flock
#   2. small tools: rsync and tmux (apt)
#   3. tinker-cookbook 0.5.7 in /opt/tc (CPU torch), used only to merge the adapters
#   4. download the bf16 base model and the seven adapters (pinned revisions, models.json)
#   5. merge the two "premerge" models into the base -> /models/<folder> (1 to 2.5 minutes each); the other trained
#      models are merged the first time generate.py uses them (disk: at most 3 merged models at once), then check
#   6. data, tools, reference copy of the paper and code, work folders
#   7. smoke test (loads one model and samples a few answers)
#   8. write /workspace/partc/READY
# Progress: /workspace/partc/STATUS (one line), log: /workspace/partc/logs/bootstrap.log. While this runs it holds
# a lock on /workspace/partc/bootstrap.lock; `gpu status` uses that lock to tell running from stopped.
# Written 19 December 2026 from the pipeline of our own earlier re-run of the paper's checkpoints; revised the same
# day after an adversarial review.
set -euo pipefail

P=/workspace/partc
M="$P/machine"
mkdir -p "$P/logs" "$P/done"
export HF_XET_HIGH_PERFORMANCE=1
export PIP_ROOT_USER_ACTION=ignore

status() { echo "$1" > "$P/STATUS.tmp" && mv "$P/STATUS.tmp" "$P/STATUS"; echo "[$(date -u +%H:%M:%S)] $1"; }
fail() { status "FAILED: $1"; exit 1; }
trap 'fail "unexpected error at line $LINENO (see logs/bootstrap.log)"' ERR

command -v flock >/dev/null || { echo "FAILED: flock is missing on this machine" > "$P/STATUS"; exit 1; }
# One copy at a time: a second start (for example `gpu prepare` while this runs) leaves at once. When the template's
# start-up script starts this, it passes on the lock it already holds (file descriptor 9, PARTC_LOCK_HELD=1).
if [ "${PARTC_LOCK_HELD:-}" != 1 ]; then
  exec 9>"$P/bootstrap.lock"
  if ! flock -n 9; then echo "bootstrap is already running"; exit 0; fi
fi
rm -f "$P/warnings"

rm -f "$P/READY"
status "1/8 checking the package and the machine"
# The package check comes first, so a package that could never reach READY fails before any download or merge.
for t in generate.py score.py smoke_test.sh; do
  [ -f "$M/tools/$t" ] || fail "the test's tool $t is missing from the package. This is our error: write to us (address in your instructions)"
done
gpu_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || true)
[ -n "$gpu_mib" ] || fail "no GPU visible (nvidia-smi failed). Run gpu destroy, then gpu setup to rent another machine"
[ "$gpu_mib" -ge 78000 ] || fail "GPU has ${gpu_mib} MiB; Part C needs an 80 GB GPU. Run gpu destroy, then gpu setup"
python3 -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" >/dev/null 2>&1 \
  || fail "the GPU does not work with this software (CUDA). Run gpu destroy, then gpu setup to rent another machine"
free_gb=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
# Needed: base 42 GB, adapters 7 GB, 3 merged models 126 GB, one merge in progress 42 GB, small files (about 220 GB).
if [ ! -d /models/untrained ] && [ "$free_gb" -lt 220 ]; then
  fail "only ${free_gb} GB free disk, about 220 GB needed. Run gpu destroy, then gpu setup"
fi

status "2/8 installing rsync and tmux"
if ! command -v rsync >/dev/null || ! command -v tmux >/dev/null; then
  (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq rsync tmux) \
    || echo "  warning: apt could not install rsync/tmux (copies fall back to tar; use gpu bg instead of tmux)"
fi

status "3/8 installing the merge tools (tinker-cookbook)"
if [ ! -f "$P/done/merge_env" ] || ! /opt/tc/bin/python -c "import tinker_cookbook" 2>/dev/null; then
  python3 -m pip install -q uv
  [ -x /opt/tc/bin/python ] || python3 -m uv venv -q /opt/tc --python 3.12
  python3 -m uv pip install -q --python /opt/tc/bin/python "tinker-cookbook==0.5.7" --torch-backend cpu
  date -u +%FT%TZ > "$P/done/merge_env"
fi

status "4/8 downloading the base model and adapters (about 3 minutes)"
python3 "$M/prepare_models.py" fetch

status "5/8 building 2 of the 7 trained models (about 2 to 5 minutes; the others are built when first used)"
/opt/tc/bin/python "$M/prepare_models.py" merge
python3 "$M/prepare_models.py" check || fail "models incomplete after merging (see logs/bootstrap.log)"

status "6/8 placing data, tools and reference files"
mkdir -p /workspace/data /workspace/tools /workspace/work/submission /workspace/reference
cp -f "$M/data/"* /workspace/data/
if [ -d "$M/tools" ]; then cp -Rf "$M/tools/." /workspace/tools/; fi
if [ -f "$M/README.md" ]; then cp -f "$M/README.md" /workspace/README.md; fi
# The paper and its code, for reading only: fetched into a temporary place, checked, then moved, so a broken
# download never sits where a candidate will read it. A failure here is reported but does not stop preparation.
if [ ! -f /workspace/reference/code/.partc_ok ]; then
  rm -rf /workspace/reference/code.tmp
  if git clone -q https://github.com/Lorenayannnnn/reward-misspecification-degrades-cot-monitorability /workspace/reference/code.tmp \
     && git -C /workspace/reference/code.tmp checkout -q 0e1128a \
     && case "$(git -C /workspace/reference/code.tmp rev-parse HEAD)" in 0e1128a*) true;; *) false;; esac; then
    rm -rf /workspace/reference/code && mv /workspace/reference/code.tmp /workspace/reference/code
    touch /workspace/reference/code/.partc_ok
  else
    echo "  warning: could not fetch the paper's code at commit 0e1128a" | tee -a "$P/warnings"
  fi
fi
if [ ! -s /workspace/reference/paper.pdf ]; then
  if curl -fsSL -m 120 -o /workspace/reference/paper.pdf.part https://arxiv.org/pdf/2610.28303v1 \
     && [ "$(head -c 4 /workspace/reference/paper.pdf.part)" = "%PDF" ]; then
    mv /workspace/reference/paper.pdf.part /workspace/reference/paper.pdf
  else
    rm -f /workspace/reference/paper.pdf.part
    echo "  warning: could not fetch the paper PDF" | tee -a "$P/warnings"
  fi
fi

# Paths for every `gpu run` / `gpu bg` command and every login shell. No API keys are placed on this machine.
cat > /root/.partc_env <<'ENV'
export MODELS_DIR=/models DATA_DIR=/workspace/data TOOLS_DIR=/workspace/tools WORK_DIR=/workspace/work
ENV
grep -q partc_env /root/.bashrc 2>/dev/null || echo '[ -f /root/.partc_env ] && . /root/.partc_env' >> /root/.bashrc

status "7/8 smoke test: loading two models and sampling a few answers (about 5 minutes)"
( cd /workspace/tools && bash smoke_test.sh ) > "$P/logs/smoke_test.log" 2>&1 \
  || fail "smoke test failed (see logs/smoke_test.log). Run gpu prepare to retry; if it fails again, tell us"

status "8/8 done"
date -u +%FT%TZ > "$P/READY"
status "READY: models in /models (some are built on first use), data in /workspace/data, tools in /workspace/tools"
