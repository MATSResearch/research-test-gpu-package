"""Put the Part C models in /models on the candidate's GPU machine. Run by bootstrap.sh, never by hand.

  python3 prepare_models.py fetch            # vLLM image's Python: download the bf16 base and the adapters
  /opt/tc/bin/python prepare_models.py merge  # tinker-cookbook venv: merge each adapter into the base
  python3 prepare_models.py check            # every model in models.json is present, complete and current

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

import json
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = Path("/models")
ADAPTERS = Path("/workspace/partc/adapters")
MARKER = ".partc_complete"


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


def load_spec() -> Spec:
    raw = json.loads((HERE / "models.json").read_text())
    b = raw["base"]
    base = Source(b["folder"], b["repo"], b["revision"], "")
    merged = [Source(m["folder"], m["repo"], m["revision"], m["path"]) for m in raw["merged"]]
    return Spec(base, merged)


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


def merge(spec: Spec) -> None:
    from tinker_cookbook import weights

    base = MODELS / spec.base.folder
    if not marker_matches(base, spec.base, spec.base) or files_complete(base):
        raise SystemExit("STOP: base model not downloaded yet (run fetch first)")
    for i, m in enumerate(spec.merged, start=1):
        out = MODELS / m.folder
        if out.exists() and marker_matches(out, m, spec.base) and not files_complete(out):
            say(f"{m.folder}: already merged, skipped")
            continue
        if out.exists():
            say(f"{m.folder}: removing an out-of-date or incomplete copy")
            shutil.rmtree(out)
        tmp = MODELS / f".tmp_{m.folder}"
        if tmp.exists():
            shutil.rmtree(tmp)
        t0 = time.time()
        say(f"merging model {i} of {len(spec.merged)}: {m.folder} (about 2.5 minutes)")
        # trust_remote_code as in our earlier re-run, so the merged weights are made the same way.
        weights.build_hf_model(base_model=str(base), adapter_path=str(ADAPTERS / m.folder), output_path=str(tmp),
                               trust_remote_code=True)
        problem = files_complete(tmp)
        if problem:
            raise SystemExit(f"STOP: merge of {m.folder} is incomplete ({problem})")
        write_marker(tmp, m, spec.base)
        tmp.rename(out)
        say(f"{m.folder}: merged in {time.time() - t0:.0f} s")


def check(spec: Spec) -> int:
    bad: list[str] = []
    for src in [spec.base, *spec.merged]:
        folder = MODELS / src.folder
        problem = "" if marker_matches(folder, src, spec.base) else "missing or built from another revision"
        problem = problem or files_complete(folder)
        if problem:
            bad.append(f"{src.folder} ({problem})")
    if bad:
        print("not ready: " + "; ".join(bad))
        return 1
    print(f"all {1 + len(spec.merged)} models present, complete and current in {MODELS}")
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
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
