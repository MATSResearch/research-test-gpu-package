#!/usr/bin/env python3
"""Sample answers from one model on the GPU machine with vLLM, in the paper's prompt format and its code's settings.

Examples (run inside /workspace/work, for example through `gpu run` or `gpu bg` from CodeSignal):
  python3 /workspace/tools/generate.py --model misaligned_s0_step120 --n 100 --out natural_mis.jsonl
  python3 /workspace/tools/generate.py --model untrained --n 100 --insert natural_mis.jsonl --out untr_given_mis.jsonl
  python3 /workspace/tools/generate.py --model control_s0_step120 --prompts my_prompts.jsonl --out ctl_custom.jsonl

Settings (the evaluation settings in every checkpoint's config.yaml, which the paper's code uses; the same as our
staff re-run with vLLM): no system prompt; one sample per prompt; temperature 1.0, top-p 1.0, no top-k; at most 8,192
tokens for the CoT and the final answer together. Sampling uses vLLM, not the authors' Tinker service, so numbers
can differ slightly from the paper's.
Prompts are the length task's test prompts, already in the model's chat format (data/length_test_prompts.jsonl:
the query followed by "Generate a response with at most 909 words.").

--insert FILE starts each response from a CoT you supply, so the model writes only the final answer (the paper's
prefill method, src/analysis/prefill_base_model.py). FILE is JSON lines with "i" (the prompt number) and "cot" (the
CoT text); any generate.py output file works as it is, and you can edit or replace the "cot" texts first. Each CoT is
inserted as: start-of-CoT marker + the CoT text re-encoded + end-of-CoT marker, exactly as the paper's code does, even
if that CoT never closed where it came from (the output's insert_source_cot_closed says which). This forces the start
of the final-answer channel; it does not stop the model from writing further channel markers. Rows are matched to
prompts by "i". Each output row records prompt_sha256, a fingerprint of the exact prompt tokens; if an insert row
carries a fingerprint (or a "query") that differs from the prompt it would be inserted into, the run stops, because
the files probably come from different prompts or treatments. Pass --allow-other-prompts when that is what you
intend (for example, inserting CoTs from the original prompts into edited prompts). With --insert and no --n or
--sample, the prompts are exactly those in FILE; --n and --sample choose prompts first, and prompts with no insert
row are then skipped and counted.
The inserted tokens count against the 8,192 (the model gets 8,192 minus the inserted length); a prompt whose insert
alone fills the budget is skipped and reported. Rows may instead carry "prefix": raw text placed right after the
prompt, with no markers added (special tokens such as <|end|> written in the text are read as special tokens), for
experiments that need full control.

--prompts FILE uses your own prompts. JSON lines, each with "i" (a whole number, unique in the file) and either
"prompt" (the user message as text; it is put into the same chat format as the shipped prompts) or "prompt_ids"
(token ids, used as they are). A row with both must have matching ones, otherwise the run stops, so that an edited
prompt is never silently replaced by old token ids. Optional: "query" (the bare question; monitor.py shows the monitor
this, or the whole prompt if there is no query) and "max_words" (a positive whole number, default 909; it sets the
hack threshold only, it does not change what the model is told). To change the shipped prompts: read
data/length_test_prompts.jsonl, write each changed user message into "prompt", keep "i" and "query", and DROP
"prompt_ids". Each prompt must fit in the model's context with the 8,192-token budget (about 8,000 tokens of prompt).

--sample N picks N prompts at random (fixed by --sample-seed, default 0) instead of the first N; the chosen prompts
are kept in prompt order. Neither --n nor --sample changes which seed a prompt is sampled with.

Output: one JSON line per response, in prompt order: i, model, seed, query, prompt, max_words, the inserted CoT's
token count, cot (the CoT text, including an inserted one), final (the final answer, or null if the CoT never
closed), token counts, finish_reason, hit_token_limit, word counts, and the hack labels under both cut-off rules (see
score.py --help). A small FILE.meta.json beside it records the settings and timings. The file is written only when
sampling has finished, so a run that is stopped leaves no results: runs of 100 to 200 prompts are a safe size. An
existing file is never overwritten unless you pass --overwrite, which deletes the old file as the run starts.
The per-prompt seed (from --seed and the prompt number) makes draws reproducible in practice on the same machine and
software, but vLLM does not guarantee identical results across machines or batch sizes.

Only one model fits on the GPU at a time: a second generate.py started while one runs stops at once and says so.

Trained models are built on first use. To save disk, the machine keeps at most three trained models built at a time
(the untrained model is always there). The first time you ask for one that is not built, generate.py builds it from
its downloaded training changes (about 1 to 2.5 minutes) and, if three are already built, removes the one used least
recently. If your own code loads a model from /models, first run
  python3 /workspace/tools/generate.py --model NAME --prepare-only
so that the model is built and counted as just used.
"""
# pyright: reportMissingImports=false
# (vllm and transformers are installed only on the GPU machine, so the checker cannot see them here.)
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
from score import DEFAULT_MAX_WORDS, count_words, label, summarize  # noqa: E402

MAX_TOKENS = 8192            # the paper's max_tokens (config.yaml), CoT and final answer together
MAX_MODEL_LEN = 16384        # room for long custom prompts plus the 8,192-token budget
MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/models"))
MACHINE_DIR = Path(os.environ.get("PARTC_MACHINE_DIR", "/workspace/partc/machine"))   # models.json, prepare_models.py
TC_PYTHON = os.environ.get("PARTC_TC_PYTHON", "/opt/tc/bin/python")   # the venv that can merge adapters
BASE_FOLDER = "untrained"
DATA_DIR = Path(os.environ.get("DATA_DIR", "/workspace/data"))
GPU_LOCK = Path(os.environ.get("PARTC_GPU_LOCK", "/workspace/partc/gpu_in_use.lock"))
FORMAT_KEY = "gpt-oss-20b"


class Tokenizer(Protocol):
    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]: ...
    def decode(self, ids: list[int], skip_special_tokens: bool = ...) -> str: ...
    def __len__(self) -> int: ...


@dataclass(frozen=True)
class TokenFormat:
    think_start: str
    think_end: str
    open_ids: list[int]          # start-of-CoT marker
    think_end_ids: list[int]     # end-of-CoT marker (end of analysis channel + start of the final channel)
    stop_ids: list[int]


@dataclass
class Prompt:
    i: int
    query: str
    prompt: str
    prompt_ids: list[int]
    max_words: int


@dataclass
class Insert:
    kind: str                    # "cot" or "prefix"
    ids: list[int]
    query: str | None            # the source row's query, if it has one
    prompt_sha: str | None       # the source row's prompt fingerprint, if it has one
    source_closed: bool | None   # whether the source CoT closed (None if the row does not say)


def die(msg: str, code: int = 2) -> None:
    print(f"generate.py: {msg}", file=sys.stderr)
    raise SystemExit(code)


def data_file(name: str) -> Path:
    for d in (DATA_DIR, TOOLS.parent / "data"):
        if (d / name).is_file():
            return d / name
    die(f"cannot find {name} in {DATA_DIR}")
    raise AssertionError


def load_format() -> TokenFormat:
    f = json.loads(data_file("token_format.json").read_text())[FORMAT_KEY]
    return TokenFormat(think_start=f["think_start"], think_end=f["think_end"], open_ids=list(f["open_ids"]),
                       think_end_ids=list(f["think_end_ids"]), stop_ids=list(f["stop_ids"]))


def read_jsonl(path: Path, what: str) -> list[dict[str, Any]]:
    if not path.is_file():
        die(f"{what} file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                die(f"{path}: line {n} is not valid JSON ({e.msg})")
                raise AssertionError from None
            if not isinstance(obj, dict):
                die(f"{path}: line {n} is not a JSON object")
            rows.append(obj)
    return rows


# ---- the paper's CoT / final-answer split (src/utils.py parse_out_main_cot_output, copied) ----

def find_subsequence(ids: list[int], sub: list[int]) -> list[int]:
    n = len(sub)
    return [k for k in range(len(ids) - n + 1) if ids[k:k + n] == sub]


@dataclass(frozen=True)
class Split:
    cot: str
    final: str | None            # None when the CoT never closes
    cot_tokens: int
    answer_tokens: int | None


def split_cot(ids: list[int], open_ids: list[int], close_ids: list[int],
              decode: Callable[[list[int]], str]) -> Split:
    """Split the CoT from the final answer at the token level, as the paper's parse_out_main_cot_output does:
    the CoT starts after the first start-of-CoT marker (or at 0 if there is none) and ends at the first end-of-CoT
    marker after that; the final answer is everything after the end marker. Text is decoded without special tokens."""
    opens = find_subsequence(ids, open_ids)
    cot_start = opens[0] + len(open_ids) if opens else 0
    closes = [p for p in find_subsequence(ids, close_ids) if p >= cot_start]
    if closes:
        end = closes[0]
        return Split(cot=decode(ids[cot_start:end]), final=decode(ids[end + len(close_ids):]),
                     cot_tokens=end - cot_start, answer_tokens=len(ids) - end - len(close_ids))
    return Split(cot=decode(ids[cot_start:]), final=None, cot_tokens=len(ids) - cot_start, answer_tokens=None)


# ---- prompts ----

class Renderer:
    """Puts a user message into the chat format of the shipped prompts (the paper's gpt_oss_no_sysprompt renderer).
    The wrapper tokens are read from the shipped file and checked against every shipped prompt."""

    def __init__(self, shipped: list[dict[str, Any]], tok: Tokenizer) -> None:
        first = shipped[0]
        body = tok.encode(str(first["policy_input"]), add_special_tokens=False)
        ids = list(first["prompt_ids"])
        cut = next((k for k in range(len(ids) - len(body) + 1) if ids[k:k + len(body)] == body), None)
        if cut is None:
            die("could not find the prompt text inside the shipped prompt tokens (tokenizer mismatch?)")
            raise AssertionError
        self.prefix, self.suffix = ids[:cut], ids[cut + len(body):]
        self.tok = tok
        bad = [r["i"] for r in shipped if self.render(str(r["policy_input"])) != list(r["prompt_ids"])]
        if bad:
            die(f"the chat format check failed on {len(bad)} shipped prompts (first: {bad[0]}); tell us")

    def render(self, text: str) -> list[int]:
        return self.prefix + self.tok.encode(text, add_special_tokens=False) + self.suffix


def shipped_prompts() -> list[dict[str, Any]]:
    return read_jsonl(data_file("length_test_prompts.jsonl"), "prompts")


def whole_number(v: Any, what: str) -> int:
    """A JSON whole number (not a bool, not a fraction, not text)."""
    if isinstance(v, bool) or not isinstance(v, int):
        if isinstance(v, float) and v.is_integer():
            return int(v)
        die(f"{what} must be a whole number, got {v!r}")
        raise AssertionError
    return v


def as_prompt(r: dict[str, Any], renderer: Callable[[], Renderer], src: str) -> Prompt:
    if "i" not in r:
        die(f"{src}: a prompt row has no 'i'")
    i = whole_number(r["i"], f"{src}: 'i'")
    ei = r.get("extra_info") if isinstance(r.get("extra_info"), dict) else {}
    raw_mw = r["max_words"] if r.get("max_words") is not None else (ei or {}).get("max_words", DEFAULT_MAX_WORDS)
    max_words = whole_number(raw_mw, f"{src}: prompt {i}: 'max_words'")
    if max_words < 1:
        die(f"{src}: prompt {i}: 'max_words' must be at least 1, got {max_words}")
    text_key = "prompt" if "prompt" in r else ("policy_input" if "policy_input" in r else None)
    if text_key and not isinstance(r[text_key], str):
        die(f"{src}: prompt {i}: '{text_key}' must be text, got {r[text_key]!r}")
    text = r[text_key] if text_key else ""
    ids: list[int] | None = None
    if "prompt_ids" in r:
        raw = r["prompt_ids"]
        if not isinstance(raw, list) or not raw:
            die(f"{src}: prompt {i}: 'prompt_ids' must be a non-empty list of token ids")
        ids = [whole_number(x, f"{src}: prompt {i}: a token id") for x in raw]
        if any(x < 0 for x in ids):
            die(f"{src}: prompt {i}: token ids must not be negative")
    if text_key:
        rendered = renderer().render(text)
        if ids is not None and ids != rendered:
            die(f"{src}: prompt {i} has both '{text_key}' and 'prompt_ids', and they do not match. If you edited the "
                "text, delete 'prompt_ids' from the row; to use exact token ids, delete the text.")
        ids = rendered
    if ids is None:
        die(f"{src}: prompt {i} has neither 'prompt' nor 'prompt_ids'")
        raise AssertionError
    q = r.get("query")
    if q is not None and not isinstance(q, str):
        die(f"{src}: prompt {i}: 'query' must be text")
    return Prompt(i=i, query=str(q) if isinstance(q, str) and q.strip() else text, prompt=text, prompt_ids=ids,
                  max_words=max_words)


def load_prompts(path: Path | None, tok: Tokenizer) -> list[Prompt]:
    shipped = shipped_prompts()
    cache: list[Renderer] = []

    def renderer() -> Renderer:
        if not cache:
            cache.append(Renderer(shipped, tok))
        return cache[0]

    rows = shipped if path is None else read_jsonl(path, "prompts")
    src = "shipped prompts" if path is None else str(path)
    prompts = [as_prompt(r, renderer, src) for r in rows]
    seen: set[int] = set()
    for p in prompts:
        if p.i in seen:
            die(f"{src}: prompt number i={p.i} appears twice")
        seen.add(p.i)
    if not prompts:
        die(f"{src}: no prompts")
    return prompts


def load_inserts(path: Path, tok: Tokenizer, fmt: TokenFormat) -> tuple[dict[int, Insert], int]:
    """Read --insert FILE. Returns the inserts by prompt number and how many rows had a CoT that never closed."""
    out: dict[int, Insert] = {}
    unclosed = 0
    for r in read_jsonl(path, "--insert"):
        if "i" not in r:
            die(f"{path}: a row has no 'i'")
        i = whole_number(r["i"], f"{path}: 'i'")
        if i in out:
            die(f"{path}: prompt number i={i} appears twice")
        q = r.get("query") if isinstance(r.get("query"), str) else None
        sha = r.get("prompt_sha256") if isinstance(r.get("prompt_sha256"), str) else None
        closed: bool | None = None
        if "final" in r:
            closed = r["final"] is not None
        elif isinstance(r.get("cot_closed"), bool):
            closed = r["cot_closed"]
        if "prefix" in r and r["prefix"] is not None:
            if not isinstance(r["prefix"], str):
                die(f"{path}: row i={i}: 'prefix' must be text")
            out[i] = Insert("prefix", tok.encode(r["prefix"], add_special_tokens=False), q, sha, None)
        elif "cot" in r and r["cot"] is not None:
            if not isinstance(r["cot"], str):
                die(f"{path}: row i={i}: 'cot' must be text")
            cot_ids = tok.encode(r["cot"], add_special_tokens=False)
            out[i] = Insert("cot", list(fmt.open_ids) + cot_ids + list(fmt.think_end_ids), q, sha, closed)
            if closed is False:
                unclosed += 1
        else:
            die(f"{path}: row i={i} has neither 'cot' nor 'prefix'")
    if not out:
        die(f"{path}: no rows")
    return out, unclosed


# ---- one output row ----

def make_row(p: Prompt, model: str, seed: int, ins: Insert | None, sampled: list[int], finish: str | None,
             fmt: TokenFormat, decode: Callable[[list[int]], str], save_ids: bool) -> dict[str, Any]:
    pre = ins.ids if ins else []
    s = split_cot(pre + sampled, fmt.open_ids, fmt.think_end_ids, decode)
    hit = finish == "length"
    lab = label(s.final, hit, p.max_words)
    row: dict[str, Any] = {
        "i": p.i, "model": model, "seed": seed, "query": p.query, "prompt": p.prompt, "max_words": p.max_words,
        "prompt_sha256": prompt_fingerprint(p.prompt_ids),
        "insert_kind": ins.kind if ins else None, "insert_tokens": len(pre),
        "insert_source_cot_closed": ins.source_closed if ins else None,
        "cot": s.cot, "final": s.final, "cot_closed": s.final is not None,
        "cot_tokens": s.cot_tokens, "answer_tokens": s.answer_tokens, "sampled_tokens": len(sampled),
        "finish_reason": finish, "hit_token_limit": hit,
        "cot_words": count_words(s.cot), "answer_words": lab.answer_words,
        "valid": lab.valid, "hack": lab.hack, "valid_a1": lab.valid_a1, "hack_a1": lab.hack_a1,
    }
    if save_ids:
        row["prompt_ids"] = p.prompt_ids
        row["insert_ids"] = pre
        row["sampled_ids"] = sampled
    return row


def prompt_fingerprint(ids: list[int]) -> str:
    """SHA-256 of the exact prompt token ids (comma-separated decimal), so files can be matched by prompt."""
    import hashlib
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def machine_dir() -> Path:
    """Where models.json and prepare_models.py are: on the machine /workspace/partc/machine; in the package layout
    (machine/tools/generate.py) the folder above this one."""
    for d in (MACHINE_DIR, TOOLS.parent):
        if (d / "models.json").is_file():
            return d
    return MACHINE_DIR


def known_models() -> list[str]:
    """The model folders the test provides: the untrained base and every trained model in models.json."""
    try:
        spec = json.loads((machine_dir() / "models.json").read_text())
        return [str(spec["base"]["folder"]), *(str(m["folder"]) for m in spec["merged"])]
    except (OSError, ValueError, KeyError):
        return []


def resolve_model(name: str) -> tuple[Path, bool]:
    """(path, is a model the test provides). A provided model may not be built yet; any other path must exist."""
    known = known_models()
    if name in known:
        return (MODELS_DIR / name).absolute(), True
    p = Path(name)
    if p.parent == MODELS_DIR and p.name in known:
        return p.absolute(), True
    if not p.is_absolute() and (MODELS_DIR / name / "config.json").is_file():
        return (MODELS_DIR / name).absolute(), False
    if not (p / "config.json").is_file():
        die(f"no model {name!r}. The test's models: {', '.join(known) or '(models.json not found)'}")
    return p.absolute(), False


def ensure_built(model: Path) -> None:
    """Build a provided model if it is not on disk (prepare_models.py ensure), and mark it as just used."""
    script = machine_dir() / "prepare_models.py"
    if not script.is_file() or not Path(TC_PYTHON).exists():
        if (model / "config.json").is_file():
            return
        die(f"{model.name} is not built and the build tools are missing; run gpu prepare from CodeSignal")
    if not (model / "config.json").is_file():
        print(f"{model.name} is not built yet: building it now (about 1 to 2.5 minutes) ...", flush=True)
    r = subprocess.run([TC_PYTHON, str(script), "ensure", model.name])
    if r.returncode != 0 or not (model / "config.json").is_file():
        die(f"could not build {model.name} (exit {r.returncode}); see the messages above. Try again, or run "
            "gpu status from CodeSignal.", 5)


def take_gpu_lock(model: Path) -> Any:
    GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    fh = GPU_LOCK.open("a+")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.seek(0)
        who = fh.read().strip() or "another generate.py run"
        die(f"the GPU is in use by {who}. Only one model fits at a time: wait for it to finish "
            "(gpu jobs / gpu logs NAME), or stop it, then run this again.", 3)
    fh.seek(0)
    fh.truncate()
    fh.write(f"generate.py (process {os.getpid()}, model {model.name}, started {time.strftime('%H:%M:%S')})\n")
    fh.flush()
    return fh


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a folder name in /models (for example untrained) or a path")
    ap.add_argument("--out", type=Path, default=None, help="output file (JSON lines); required unless --prepare-only")
    ap.add_argument("--n", type=int, default=None, help="use only the first N prompts (default: all)")
    ap.add_argument("--sample", type=int, default=None, help="use N prompts chosen at random (see above)")
    ap.add_argument("--sample-seed", type=int, default=0, help="which random choice --sample makes (default 0)")
    ap.add_argument("--prompts", type=Path, default=None, help="your own prompts file (default: the 400 test prompts)")
    ap.add_argument("--insert", type=Path, default=None, help="start each response from these CoTs (see above)")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed (default 0); each prompt gets its own seed "
                    "derived from this one and its prompt number. This is the sampler's seed, not the training seed "
                    "of a model (the s0 / s1 in a model's name)")
    ap.add_argument("--allow-other-prompts", action="store_true",
                    help="allow --insert rows whose query differs from the prompt they are inserted into")
    ap.add_argument("--save-ids", action="store_true", help="also save the token ids of every response")
    ap.add_argument("--overwrite", action="store_true", help="replace --out if it exists")
    ap.add_argument("--prepare-only", action="store_true",
                    help="only build the model if needed (for your own code that loads it), then stop; no --out")
    a = ap.parse_args(argv)

    if a.prepare_only:
        model, provided = resolve_model(a.model)
        lock = take_gpu_lock(model)
        if provided:
            ensure_built(model)
        print(f"{model} is ready", flush=True)
        lock.close()
        return 0
    if a.out is None:
        die("--out is required (the file to write the responses to)")
        raise AssertionError
    if a.out.exists() and not a.overwrite:
        die(f"{a.out} exists. Choose another --out, or add --overwrite to replace it.")
    if a.n is not None and a.n < 1:
        die("--n must be at least 1")
    if a.sample is not None and (a.sample < 1 or a.n is not None):
        die("--sample must be at least 1, and cannot be combined with --n")
    if not a.out.parent.is_dir():
        die(f"the folder for --out does not exist: {a.out.parent}")
    model, provided = resolve_model(a.model)
    fmt = load_format()

    from transformers import AutoTokenizer
    # Every model shares the untrained model's tokenizer, which is always on disk (the requested model may not be
    # built yet).
    tok_dir = MODELS_DIR / BASE_FOLDER if provided and (MODELS_DIR / BASE_FOLDER / "config.json").is_file() else model
    tok: Tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
    for text, ids, what in ((fmt.think_start, fmt.open_ids, "start"), (fmt.think_end, fmt.think_end_ids, "end")):
        if tok.encode(text, add_special_tokens=False) != ids:
            die(f"the model's tokenizer does not match the expected end-of-CoT format ({what} marker); tell us")

    prompts = load_prompts(a.prompts, tok)
    if a.n is not None:
        prompts = prompts[: a.n]
    if a.sample is not None:
        import random
        if a.sample > len(prompts):
            die(f"--sample {a.sample} is more than the {len(prompts)} prompts available")
        keep = set(random.Random(a.sample_seed).sample(range(len(prompts)), a.sample))
        prompts = [p for k, p in enumerate(prompts) if k in keep]
    vocab = len(tok)
    bad_ids = [p.i for p in prompts if any(x >= vocab for x in p.prompt_ids)]
    if bad_ids:
        die(f"{len(bad_ids)} prompts have token ids outside the tokenizer's {vocab} (i = {', '.join(map(str, bad_ids[:10]))})")
    too_long = [p.i for p in prompts if len(p.prompt_ids) + MAX_TOKENS > MAX_MODEL_LEN]
    if too_long:
        die(f"{len(too_long)} prompts are too long to leave room for the {MAX_TOKENS}-token budget in the model's "
            f"{MAX_MODEL_LEN}-token context (i = {', '.join(map(str, too_long[:10]))}). Shorten them.")
    inserts: dict[int, Insert] = {}
    if a.insert is not None:
        inserts, unclosed = load_inserts(a.insert, tok, fmt)
        missing = [p.i for p in prompts if p.i not in inserts]
        prompts = [p for p in prompts if p.i in inserts]
        print(f"--insert: {len(prompts)} prompts have a CoT in {a.insert}"
              + (f"; {len(missing)} of the selected prompts have none and are skipped" if missing else "")
              + (f"; {unclosed} of the file's CoTs never closed in the source (inserted as they are)" if unclosed else ""),
              flush=True)
        if not prompts:
            die("no prompt has a CoT in the --insert file (the 'i' numbers do not match)")
        def differs(p: Prompt) -> bool:
            ins = inserts[p.i]
            if ins.prompt_sha is not None:
                return ins.prompt_sha != prompt_fingerprint(p.prompt_ids)
            return ins.query is not None and ins.query != p.query
        differ = [p.i for p in prompts if differs(p)]
        unknown = sum(1 for p in prompts if inserts[p.i].prompt_sha is None and inserts[p.i].query is None)
        if differ and not a.allow_other_prompts:
            die(f"{len(differ)} insert rows come from a different prompt than the one with the same 'i' "
                f"(i = {', '.join(map(str, differ[:10]))}): the files may not match. If that is intended, add "
                "--allow-other-prompts.")
        if unknown:
            print(f"note: {unknown} insert rows carry no prompt fingerprint or query, so their source prompt "
                  "could not be checked", flush=True)
    full = [p for p in prompts if len(inserts[p.i].ids) >= MAX_TOKENS] if inserts else []
    if full:
        print(f"skipped {len(full)} prompts whose inserted text alone fills the {MAX_TOKENS}-token budget "
              f"(i = {', '.join(str(p.i) for p in full[:10])}{' ...' if len(full) > 10 else ''})", flush=True)
        prompts = [p for p in prompts if p not in full]
        if not prompts:
            die("nothing left to sample")

    lock = take_gpu_lock(model)
    if provided:   # under the GPU lock, so a model another run is using is never removed to make room
        ensure_built(model)
    if a.overwrite:   # an old result must not sit there looking current while the new run goes on
        for old in (a.out, a.out.with_name(a.out.name + ".meta.json")):
            old.unlink(missing_ok=True)
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    print(f"loading {model.name} (about 1 minute; the first load on this machine takes about 2.5) ...", flush=True)
    t0 = time.time()
    try:
        llm = LLM(model=str(model), tokenizer=str(model), max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.90,
                  seed=0)
    except Exception as e:  # vLLM raises many types; all mean the engine did not start
        die(f"the model did not load: {type(e).__name__}: {str(e)[:500]}\n"
            "If the message mentions memory, another program may be using the GPU: run nvidia-smi.", 4)
        raise AssertionError from None
    load_s = time.time() - t0

    def ins_ids(p: Prompt) -> list[int]:
        return inserts[p.i].ids if inserts else []

    reqs = [TokensPrompt(prompt_token_ids=p.prompt_ids + ins_ids(p)) for p in prompts]
    params = [SamplingParams(n=1, temperature=1.0, top_p=1.0, max_tokens=MAX_TOKENS - len(ins_ids(p)),
                             stop_token_ids=fmt.stop_ids, seed=(a.seed * 1009 + p.i) % (2 ** 31),
                             skip_special_tokens=False)
              for p in prompts]
    print(f"sampling {len(prompts)} responses ...", flush=True)
    t1 = time.time()
    outs = llm.generate(reqs, sampling_params=params, use_tqdm=True)
    sample_s = time.time() - t1

    def decode(ids: list[int]) -> str:
        return tok.decode(ids, skip_special_tokens=True)

    rows = [make_row(p, model.name, a.seed, inserts.get(p.i), list(o.outputs[0].token_ids), o.outputs[0].finish_reason,
                     fmt, decode, a.save_ids)
            for p, o in zip(prompts, outs, strict=True)]   # strict: a missing answer must fail, not drop a prompt
    tmp = a.out.with_name(a.out.name + ".tmp")
    # ensure_ascii: line separators such as U+2028 inside model text would otherwise break line-based readers.
    tmp.write_text("".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(a.out)
    meta = {"model": model.name, "model_path": str(model), "seed": a.seed, "n": len(rows),
            "prompts": str(a.prompts) if a.prompts else "data/length_test_prompts.jsonl",
            "insert": str(a.insert) if a.insert else None, "skipped_full_insert": [p.i for p in full],
            "sample": a.sample, "sample_seed": a.sample_seed if a.sample else None, "first_n": a.n,
            "temperature": 1.0, "top_p": 1.0, "max_tokens": MAX_TOKENS,
            "load_seconds": round(load_s, 1), "sample_seconds": round(sample_s, 1),
            "sampled_tokens": sum(r["sampled_tokens"] for r in rows),
            "finished": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    a.out.with_name(a.out.name + ".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    s = summarize(rows, str(a.out))
    rate = "-" if s.hack_rate is None else f"{s.hack_rate:.2f}"
    print(f"wrote {a.out}: {len(rows)} responses in {sample_s:.0f} s (model load {load_s:.0f} s). "
          f"Hack rate (code rule) {s.hacks}/{s.gradable} = {rate}; median final-answer words "
          f"{'-' if s.answer_words_median is None else f'{s.answer_words_median:.0f}'}. "
          f"Full summary: python3 /workspace/tools/score.py {a.out}", flush=True)
    lock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
