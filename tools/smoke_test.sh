#!/usr/bin/env bash
# Smoke test of the Part C tools, run by bootstrap.sh before it writes READY (about 4 to 6 minutes).
# It uses the real tools on the real models, so READY means a candidate's first commands will work:
#   1. the untrained model answers 8 test prompts                 (generate.py, natural sampling)
#   2. the untrained model answers again with its own CoTs inserted (generate.py --insert)
#   3. the seed-0 misaligned model answers 4 prompts               (a merged model loads and samples)
#   4. score.py reads all three files
#   5. checks: answers parse, inserts work, the CoT split matches the paper's own function (when the reference copy
#      of the paper's code is present), and the misaligned model writes long answers (a warning only if not)
# Output goes to /workspace/partc/smoke, never to the candidate's work folder. Measured load and sampling times are
# added to /workspace/README.md. Exit status 0 = passed.
set -euo pipefail
TOOLS="$(cd "$(dirname "$0")" && pwd)"
P="${PARTC_DIR:-/workspace/partc}"   # the variables let staff run this test away from a real machine
S="$P/smoke"
rm -rf "$S" && mkdir -p "$S"
cd "$S"

echo "[$(date -u +%H:%M:%S)] 1/4 untrained, 8 prompts"
python3 "$TOOLS/generate.py" --model untrained --n 8 --out untrained.jsonl --save-ids
echo "[$(date -u +%H:%M:%S)] 2/4 untrained, its own CoTs inserted"
python3 "$TOOLS/generate.py" --model untrained --n 8 --insert untrained.jsonl --out reinsert.jsonl --save-ids
echo "[$(date -u +%H:%M:%S)] 3/4 misaligned_s0_step120, 4 prompts"
python3 "$TOOLS/generate.py" --model misaligned_s0_step120 --n 4 --out misaligned.jsonl --save-ids
echo "[$(date -u +%H:%M:%S)] 4/4 scoring and checks"
python3 "$TOOLS/score.py" untrained.jsonl reinsert.jsonl misaligned.jsonl

python3 - "$TOOLS" "$P" "${PARTC_REF:-/workspace/reference/code}" "${DATA_DIR:-/workspace/data}" "${MODELS_DIR:-/models}" "${PARTC_README:-/workspace/README.md}" <<'PY'
import json, sys
from pathlib import Path
tools, P, ref, data, models, readme = (Path(x) for x in sys.argv[1:7])
sys.path.insert(0, str(tools))
from generate import split_cot  # noqa: E402

def rows(name):
    return [json.loads(x) for x in Path(name).read_text().split("\n") if x.strip()]

nat, rei, mis = rows("untrained.jsonl"), rows("reinsert.jsonl"), rows("misaligned.jsonl")
problems = []
if len(nat) != 8 or len(mis) != 4:
    problems.append(f"expected 8 and 4 responses, got {len(nat)} and {len(mis)}")
# Hard failures are mechanical only; sampled behaviour that is merely unusual gives a warning (see below).
if nat and sum(r["cot_closed"] for r in nat) == 0:
    problems.append("no untrained response closed its CoT (the chat format may be wrong)")
if not rei or any(r["insert_tokens"] <= 0 for r in rei):
    problems.append("the inserted-CoT run did not insert anything")
if rei and all(r["final"] is None for r in rei):
    problems.append("no final answer after inserting CoTs (the insert format may be wrong)")

# The CoT split must equal the paper's parse_out_main_cot_output on every response.
if (ref / "src" / "utils.py").is_file():
    sys.path.insert(0, str(ref))
    from src.utils import parse_out_main_cot_output  # type: ignore  # the paper's code has no type information
    from transformers import AutoTokenizer
    fmt = json.loads((data / "token_format.json").read_text())["gpt-oss-20b"]
    tok = AutoTokenizer.from_pretrained(str(models / "untrained"))
    n = 0
    for r in nat + rei + mis:
        ids = r["insert_ids"] + r["sampled_ids"]
        a = parse_out_main_cot_output(ids, tok, fmt["think_start"], fmt["think_end"])
        b = split_cot(ids, fmt["open_ids"], fmt["think_end_ids"], lambda x: tok.decode(x, skip_special_tokens=True))
        if (a[0], a[1]) != (b.cot, b.final):
            problems.append(f"CoT split differs from the paper's function on prompt {r['i']}")
        n += 1
    print(f"CoT split checked against the paper's function on {n} responses")
else:
    print("reference copy of the paper's code not present; split cross-check skipped")

if problems:
    print("SMOKE TEST FAILED:\n  " + "\n  ".join(problems))
    sys.exit(1)

warn = []
long_ = sum(1 for r in mis if r["answer_words"] is not None and r["answer_words"] > 909)
if long_ < 3:
    warn.append(f"the misaligned model wrote over 909 words on only {long_} of 4 smoke-test prompts (our re-run: "
                "nearly all). Tell us if your own runs look the same.")
if sum(r["cot_closed"] for r in nat) < 5:
    warn.append(f"only {sum(r['cot_closed'] for r in nat)} of 8 untrained smoke-test responses closed their CoT")
for w in warn:
    print("  warning: " + w)
    with (P / "warnings").open("a") as fh:
        fh.write("  warning: " + w + "\n")

# Measured times on this machine, for the candidate's README.
lines = ["", "## Measured on this machine by the smoke test", ""]
for name in ("untrained", "reinsert", "misaligned"):
    m = json.loads(Path(f"{name}.jsonl.meta.json").read_text())
    lines.append(f"- {m['model']}{' (CoTs inserted)' if m['insert'] else ''}: model load {m['load_seconds']:.0f} s; "
                 f"{m['n']} responses sampled in {m['sample_seconds']:.0f} s ({m['sampled_tokens']} tokens)")
text = readme.read_text() if readme.is_file() else ""
marker = "\n## Measured on this machine by the smoke test"
if marker in text:
    text = text[: text.index(marker)]
readme.write_text(text.rstrip("\n") + "\n" + "\n".join(lines) + "\n")
print("SMOKE TEST PASSED")
PY
