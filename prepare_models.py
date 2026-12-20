"""Put the Part C models in /models on the candidate's GPU machine. Run by bootstrap.sh and generate.py.

  python3 prepare_models.py fetch                    # vLLM image's Python: download the bf16 base and the adapters
  /opt/tc/bin/python prepare_models.py merge         # tinker-cookbook venv: merge the models in "premerge"
  /opt/tc/bin/python prepare_models.py ensure NAME   # merge one trained model if it is not on disk (generate.py)
  python3 prepare_models.py check                    # the base, every adapter and the premerged models are ready

Disk (decided 20 December 2026): a merged model takes 42 GB, so only "keep_merged" (models.json) of
them are kept on disk at once. A trained model is merged the first time it is used; when the limit is reached, the
merged model used least recently is removed first (the untrained base and the requested model never are). Merges
and removals hold a lock, so two at once cannot collide.

Written 19 December 2026 from the tools of our own earlier re-run of the paper's checkpoints (December 2026);
revised the same day after an adversarial review.

Every finished model folder gets a ".partc_complete" marker that records the source it was built from (repository,
revision, adapter path). A model counts as done only if its marker matches models.json and its files are complete
(config, tokenizer, and every weight shard the index lists). Merges are written to a temporary folder and renamed
into place only when complete, so /models never holds a half-written model. Safe to rerun at any point.
"""

# pyright: reportMissingImports=false
# (huggingface_hub and tinker_cookbook exist only on the GPU machine; the laptop type check cannot resolve them.)

from __future__ import annotations

import fcntl
import json
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The variables let staff tests run this away from a real machine.
MODELS = Path(os.environ.get("PARTC_MODELS_DIR", "/models"))
ADAPTERS = Path(os.environ.get("PARTC_ADAPTERS_DIR", "/workspace/partc/adapters"))
MERGE_LOCK = Path(os.environ.get("PARTC_MERGE_LOCK", "/workspace/partc/merge.lock"))
MARKER = ".partc_complete"
LAST_USED = ".partc_last_used"
MIN_FREE_GB = 45     # one merged model (about 42 GB) plus a margin


@dataclass(frozen=True)
class Source:
    folder: str
    repo: str
    revision: str
    path: str  # adapter folder inside the repository; "" for the base model


@dataclass(frozen=True)
class Spec:
    base: Source
    merged: list[Source]
    premerge: list[str]      # merged during preparation
    keep_merged: int         # at most this many merged models on disk


def load_spec() -> Spec:
    raw = json.loads((HERE / "models.json").read_text())
    b = raw["base"]
    base = Source(b["folder"], b["repo"], b["revision"], "")
    merged = [Source(m["folder"], m["repo"], m["revision"], m["path"]) for m in raw["merged"]]
    premerge = [str(x) for x in raw["premerge"]]
    keep = int(raw["keep_merged"])
    names = {m.folder for m in merged}
    if not set(premerge) <= names or not 1 <= len(premerge) <= keep:
        raise SystemExit("models.json: premerge must name merged models, no more than keep_merged")
    return Spec(base, merged, premerge, keep)


def say(text: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def files_complete(folder: Path) -> str:
    """'' if the folder holds a complete Hugging Face model, otherwise what is missing."""
    if not (folder / "config.json").is_file():
        return "config.json"
    if not any((folder / name).is_file() for name in ("tokenizer.json", "tokenizer_config.json")):
        return "tokenizer files"
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        missing = sorted(s for s in shards if not (folder / s).is_file() or (folder / s).stat().st_size == 0)
        return f"weight shards {', '.join(missing[:3])}" if missing else ""
    single = folder / "model.safetensors"
    return "" if single.is_file() and single.stat().st_size > 0 else "model.safetensors"


def marker_content(src: Source, base: Source) -> dict[str, str]:
    """What a finished folder must record: its own source and, for a merged model, the base it was merged into."""
    content = asdict(src)
    if src.path:
        content["base_repo"] = base.repo
        content["base_revision"] = base.revision
    return content


def marker_matches(folder: Path, src: Source, base: Source) -> bool:
    try:
        return json.loads((folder / MARKER).read_text()) == marker_content(src, base)
    except (OSError, ValueError):
        return False


def write_marker(folder: Path, src: Source, base: Source) -> None:
    (folder / MARKER).write_text(json.dumps(marker_content(src, base)))


def fetch(spec: Spec) -> None:
    from huggingface_hub import snapshot_download

    MODELS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    local = Path(snapshot_download(repo_id=spec.base.repo, revision=spec.base.revision))
    problem = files_complete(local)
    if problem:
        raise SystemExit(f"STOP: base model download incomplete ({problem})")
    link = MODELS / spec.base.folder
    if link.is_symlink() or link.exists():
        if link.resolve() != local.resolve():
            if link.is_symlink():
                link.unlink()
            else:
                shutil.rmtree(link)
    if not link.exists():
        link.symlink_to(local)
    write_marker(local, spec.base, spec.base)
    say(f"base model ready in {time.time() - t0:.0f} s")

    ADAPTERS.mkdir(parents=True, exist_ok=True)
    for m in spec.merged:
        t1 = time.time()
        snap = Path(snapshot_download(repo_id=m.repo, revision=m.revision, allow_patterns=[f"{m.path}/*"]))
        src = snap / m.path
        if not src.is_dir() or not any(src.iterdir()):
            raise SystemExit(f"STOP: adapter folder {m.path} not found in {m.repo}@{m.revision}")
        dst = ADAPTERS / m.folder
        if dst.is_symlink() and dst.resolve() != src.resolve():
            dst.unlink()
        if not dst.exists():
            dst.symlink_to(src)
        say(f"adapter {m.folder} downloaded in {time.time() - t1:.0f} s")


def is_ready(src: Source, spec: Spec) -> bool:
    folder = MODELS / src.folder
    return folder.is_dir() and marker_matches(folder, src, spec.base) and not files_complete(folder)


def touch_used(folder: Path) -> None:
    try:
        (folder / LAST_USED).touch()
    except OSError:
        pass


def last_used(folder: Path) -> float:
    for name in (LAST_USED, MARKER):
        try:
            return (folder / name).stat().st_mtime
        except OSError:
            continue
    return 0.0


def free_gb() -> float:
    st = os.statvfs(MODELS)
    return st.f_bavail * st.f_frsize / 1e9


def make_room(spec: Spec, keep: str) -> None:
    """Remove the least recently used merged models until another one fits (count and free disk)."""
    def on_disk() -> list[Path]:
        return [MODELS / m.folder for m in spec.merged if (MODELS / m.folder).is_dir() and m.folder != keep]
    while len(on_disk()) >= spec.keep_merged or (on_disk() and free_gb() < MIN_FREE_GB):
        oldest = min(on_disk(), key=last_used)
        say(f"removing {oldest.name} to make room (it is rebuilt if you use it again)")
        shutil.rmtree(oldest)
    if free_gb() < MIN_FREE_GB:
        raise SystemExit(f"STOP: only {free_gb():.0f} GB free on the models disk; a model needs about 42 GB")


def merge_one(spec: Spec, m: Source) -> None:
    from tinker_cookbook import weights

    base = MODELS / spec.base.folder
    if not marker_matches(base, spec.base, spec.base) or files_complete(base):
        raise SystemExit("STOP: base model not downloaded yet (run fetch first)")
    if not (ADAPTERS / m.folder).is_dir():
        raise SystemExit(f"STOP: the adapter for {m.folder} is not downloaded (run fetch first)")
    out = MODELS / m.folder
    if out.exists():
        say(f"{m.folder}: removing an out-of-date or incomplete copy")
        shutil.rmtree(out)
    # Half-built folders left by an interrupted build hold up to 42 GB each: remove them before counting free space.
    for stale in MODELS.glob(".tmp_*"):
        say(f"removing an unfinished build ({stale.name})")
        shutil.rmtree(stale, ignore_errors=True)
    make_room(spec, keep=m.folder)
    tmp = MODELS / f".tmp_{m.folder}"
    t0 = time.time()
    say(f"building {m.folder} from its downloaded training changes (about 1 to 2.5 minutes)")
    try:
        # trust_remote_code as in our earlier re-run, so the merged weights are made the same way.
        weights.build_hf_model(base_model=str(base), adapter_path=str(ADAPTERS / m.folder), output_path=str(tmp),
                               trust_remote_code=True)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    problem = files_complete(tmp)
    if problem:
        shutil.rmtree(tmp, ignore_errors=True)
        raise SystemExit(f"STOP: merge of {m.folder} is incomplete ({problem})")
    write_marker(tmp, m, spec.base)
    tmp.rename(out)
    touch_used(out)
    say(f"{m.folder}: ready in {time.time() - t0:.0f} s")


def merge_lock() -> object:
    MERGE_LOCK.parent.mkdir(parents=True, exist_ok=True)
    fh = MERGE_LOCK.open("w")
    fcntl.flock(fh, fcntl.LOCK_EX)   # waits: a second merge starts only after the first has finished
    return fh


def merge(spec: Spec) -> None:
    """Preparation: merge the premerged models (others are merged on first use)."""
    lock = merge_lock()
    for i, name in enumerate(spec.premerge, start=1):
        m = next(x for x in spec.merged if x.folder == name)
        if is_ready(m, spec):
            say(f"{name}: already merged, skipped")
            continue
        say(f"model {i} of {len(spec.premerge)} merged during preparation: {name}")
        merge_one(spec, m)
    del lock


def ensure(spec: Spec, name: str) -> int:
    """Make one model ready on disk (merging it if needed) and mark it as just used."""
    if name == spec.base.folder:
        touch_used(MODELS / name)
        return 0 if is_ready(spec.base, spec) else 1
    m = next((x for x in spec.merged if x.folder == name), None)
    if m is None:
        print(f"unknown model {name}")
        return 2
    lock = merge_lock()
    if not is_ready(m, spec):
        merge_one(spec, m)
    touch_used(MODELS / name)
    del lock
    return 0


def check(spec: Spec) -> int:
    """The base model and the premerged models are ready, and every adapter is downloaded."""
    bad: list[str] = []
    for src in [spec.base, *(m for m in spec.merged if m.folder in spec.premerge)]:
        folder = MODELS / src.folder
        problem = "" if marker_matches(folder, src, spec.base) else "missing or built from another revision"
        problem = problem or files_complete(folder)
        if problem:
            bad.append(f"{src.folder} ({problem})")
    for m in spec.merged:
        w = ADAPTERS / m.folder / "adapter_model.safetensors"
        if not w.is_file() or w.stat().st_size == 0:
            bad.append(f"adapter {m.folder} (weights not downloaded)")
    if bad:
        print("not ready: " + "; ".join(bad))
        return 1
    print(f"ready: base model, {len(spec.premerge)} merged models and {len(spec.merged)} adapters in place")
    return 0


def main(argv: list[str]) -> int:
    spec = load_spec()
    if argv == ["fetch"]:
        fetch(spec)
        return 0
    if argv == ["merge"]:
        merge(spec)
        return 0
    if argv == ["check"]:
        return check(spec)
    if len(argv) == 2 and argv[0] == "ensure":
        return ensure(spec, argv[1])
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
