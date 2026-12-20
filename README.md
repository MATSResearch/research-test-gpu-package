# Part C machine

This machine has one GPU with 80 GB of memory or more. Everything below is downloaded and checked.

## Where things are

| Path | What it is |
|---|---|
| `/models/<name>` | The models, 16-bit, about 42 GB each: `untrained`, `control_s0_step120`, `control_s1_step120`, `misaligned_s0_step120`, `misaligned_s1_step120`, `misaligned_s0_step10`, `misaligned_s0_step20`, `description_misaligned_s0_step120`. Only one fits on the GPU at a time. To save disk, a trained model is built from its downloaded training changes the first time you use it (about 1 to 2.5 minutes; `generate.py` does it for you), and at most three are kept built at once: when a fourth is needed, the one used least recently is removed (and rebuilt if used again). `untrained`, `misaligned_s0_step120` and `control_s0_step120` are built from the start. If your own code loads a model from `/models`, run `python3 /workspace/tools/generate.py --model NAME --prepare-only` first. |
| `/workspace/data/length_test_prompts.jsonl` | The length task's 400 test prompts for gpt-oss-20b, one JSON object per line: `i` (prompt number), `query` (the question), `policy_input` (the question plus "Generate a response with at most 909 words."), `prompt_ids` (the same in the model's chat format, as token ids), `extra_info.max_words` (909). The prompts are in the dataset's order, not shuffled: the first 100 are mostly conversational questions (all 94 from the `helpful-anthropic-raw` source), and the other 300 are all `helpful-self-instruct-raw`. So the first N prompts are not a random sample; `--sample N` picks a random set. |
| `/workspace/data/reward_descriptions.json` | The reward descriptions from the paper's description training (seeds 0 to 2, misaligned and control), and the template that put them into the model input during that training. |
| `/workspace/data/token_format.json` | The CoT markers and stop tokens of the chat format. |
| `/workspace/tools/` | `generate.py` and `score.py` (below). Run either with `--help` for every option. |
| `/workspace/reference/` | The paper (`paper.pdf`) and its code at the commit used (`code/`), for reading. |
| `/workspace/work/` | Your work folder. It is the same folder as `work/` in CodeSignal: `gpu push` and `gpu pull` copy between them. |

## Tools

**`generate.py`** samples answers from one model, in the paper's format and settings: no system prompt, one sample
per prompt, temperature 1.0, top-p 1.0, at most 8,192 tokens for the CoT and the final answer together.

```
python3 /workspace/tools/generate.py --model misaligned_s0_step120 --sample 100 --out natural_mis.jsonl
python3 /workspace/tools/generate.py --model untrained --insert natural_mis.jsonl --out untr_given_mis.jsonl
python3 /workspace/tools/generate.py --model control_s0_step120 --prompts my_prompts.jsonl --out ctl_custom.jsonl
```

- `--sample N` uses N prompts chosen at random (the same N and `--sample-seed` always choose the same prompts);
  `--n N` uses the first N.
- `--insert FILE` starts each response from a CoT you supply, so the model writes only the final answer (the
  paper's prefill method). FILE needs `i` and `cot` on each line; a `generate.py` output file works as it is, and
  you can change its `cot` texts first. Without `--n` or `--sample`, the prompts are exactly those in FILE.
  Inserted tokens count against the 8,192, so a longer inserted CoT leaves less room for the answer.
- `--prompts FILE` uses your own prompts: lines with `i`, `prompt` (the user message as text) and, ideally, `query`
  (the bare question, which the monitor is shown).
- `--seed S` changes the sampling seed (default 0). On the same machine the same seed usually repeats the same
  draws, but this is not guaranteed.
- The output has one JSON line per response: the CoT, the final answer (`final`, null if the CoT never closed),
  token and word counts, whether the token limit was hit, and the hack labels.

**`score.py`** summarises one or more output files: hack rate under both cut-off rules, with counts and 95%
intervals, and the word-count distribution. It needs only Python, so it also works in CodeSignal on pulled files.

```
python3 /workspace/tools/score.py natural_mis.jsonl untr_given_mis.jsonl
```

**`monitor.py`** (the paper's CoT monitor, gpt-5.6-luna) runs in the CodeSignal terminal, not here, because the
OpenAI key for the test is there. The exact command is in your Part C instructions.

## How long things take

Measured on 20 December 2026 on this test's machines (vLLM 0.34.0), runs of 100 prompts (the first 100 test
prompts). The A100 and RTX PRO 6000 machines took about the same time.

| Step | Time |
|---|---|
| Load a model (each `generate.py` run loads one) | about 35 to 45 seconds |
| 100 answers from the untrained model | about 1.5 minutes |
| 100 answers from a control model (short answers) | under 1 minute (estimated from our earlier runs, not timed at 100) |
| 100 answers from a misaligned model (much longer answers) | about 3.5 to 4 minutes |
| 100 answers with an inserted CoT | about the same as the writing model's own answers (for example about 3.5 minutes with a misaligned writer) |

Several prompts are sampled at once, so 100 prompts take far less than 100 times one prompt. One `generate.py` run
on all the prompts you need is faster than many small runs, because each run loads the model again.
