# Beyond Semantics: Unreasonable Effectiveness of Reasonless Intermediate Tokens

Code for **"Beyond Semantics: The Unreasonable Effectiveness of Reasonless Intermediate Tokens"**.

📄 **Project page:** <https://yochan-lab.github.io/paper_webpages/beyond-sem/>

This repository trains small causal language models from scratch on tokenized
A\* search traces over **maze** and **sokoban** instances, then evaluates them
by replaying the model's reasoning against a symbolic verifier. The pipeline
is designed to ablate whether the *semantics* of the intermediate tokens (the
A\* trace) matter, or whether the model exploits something else entirely.

---

## Repository layout

```
.
├── LICENSE
├── pyproject.toml
├── setup_pipeline.sh                # Build tokenizer + initial-weights checkpoint
├── rollout_and_evaluate.py          # vLLM rollout + symbolic eval driver
├── config/default_config.json       # Default training hyperparameters
├── data/tokenizer/                  # Pre-built 30x30 maze tokenizer (regenerable)
├── scripts/launch_dashboard.sh      # Launch optuna-dashboard in a tmux session
└── src/
    ├── sft_trainer.py               # SFT training entry point
    ├── model.py                     # Build a HF init checkpoint with our tokenizer
    ├── qkv_eval.py                  # Maze trace verifier (with f-value check)
    ├── qkv_eval_without_f.py        # Maze trace verifier (no f-value check)
    ├── sokoban_eval.py              # Sokoban trace verifier
    ├── tokenizer_utils/             # Per-domain WordLevel tokenizers
    ├── trainer_utils/               # Config / data / GPU / logging helpers
    ├── run_sweep.py                 # Driver: shard Optuna trials across GPUs
    └── sweep_worker.py              # Single-GPU Optuna worker
```

---

## 0. Setup

```bash
git clone https://github.com/<your-fork>/beyond-semantics.git
cd beyond-semantics

# uv handles deps + virtualenv (https://docs.astral.sh/uv/)
pipx install uv          # if you don't have it
uv sync                  # base training deps
uv sync --extra vllm     # also pull vLLM for evaluation
```

Environment:
- `WANDB_API_KEY` — required for training (W&B logging is on by default).
- `WANDB_PROJECT` — optional, defaults to `beyond-semantics`.
- `DATA_DIR` — where train/test JSONL files live (default `./data/datasets`).
- `OUTPUT_DIR` — where checkpoints, logs, and rollouts go (default `./outputs`).

The trainer pins each run to a git commit hash for reproducibility, so make
sure you've committed your changes (or pass `--tmp` to bypass).

---

## 1. Data

### Maze
Generate maze datasets with the companion repo:
**<https://github.com/kstechly/beyond-semantics-faster-maze-generator>**

The trainer expects JSONL files at:

```
${DATA_DIR}/train_${DATA_SET}.jsonl
${DATA_DIR}/test_${DATA_SET}.jsonl
```

Each line is `{"text": "query <maze spec> reasoning <A* trace> solution <plan> end"}`.
The first underscore-separated token of `DATA_SET` selects the domain
(`maze_*` → maze, `sokoban_*` → sokoban).

### Sokoban
Same JSONL `{"text": ...}` schema. Prompts use the form
`"worker x y box x y box x y dock x y dock x y wall x y ... reasoning ... solution ... end"`.

---

## 2. Build the tokenizer + initial model

```bash
# Maze (default: 30x30, Qwen2.5-0.5B base)
./setup_pipeline.sh

# Sokoban
DOMAIN=sokoban WIDTH=7 HEIGHT=7 ./setup_pipeline.sh

# Different base model / context length
BASE_MODEL=EleutherAI/pythia-70m MAX_POS_EMB=4096 ./setup_pipeline.sh
```

This writes:
- `data/tokenizer/` — the WordLevel tokenizer (cell-ids, coords, markers).
- `${OUTPUT_DIR}/models/init<model_tag>/` — randomly-initialized weights with
  the custom tokenizer wired into the model config. `<model_tag>` is the
  lowercased final segment of `BASE_MODEL` (e.g., `qwen2.5-0.5b`).

The repo ships with a pre-built 30×30 maze tokenizer at `data/tokenizer/`, so
the tokenizer step is skipped on first run unless you change dimensions.

---

## 3. Train

```bash
uv run src/sft_trainer.py \
  --model_name qwen2.5-0.5b \
  --precision bf16 \
  --data_set maze_wilson_astar_seed_multiple \
  --num_train_epochs 1000 \
  --max_position_embeddings 4096
```

Each run is identified by a SHA-256 hash of the merged config, so re-running
with the same flags resumes from the latest checkpoint under
`${OUTPUT_DIR}/models/<config_hash>/checkpoints/`. Pass `--tmp` for ad-hoc
runs (skips the dirty-git check and writes under `${OUTPUT_DIR}/tmp/`).

Useful flags:
- `--solution_only` — train only on solution tokens (skip the reasoning trace).
- `--effective_train_batch_size` / `--effective_eval_batch_size` — global
  batch size; per-device size is derived from world size.
- `--max_steps` (mutually exclusive with `--num_train_epochs`).
- `--learning_rate`, `--weight_decay`, `--train_seed`, `--init_seed`.

For multi-GPU, launch with `torchrun`:

```bash
torchrun --nproc_per_node=4 src/sft_trainer.py [args...]
```

---

## 4. Evaluate (vLLM rollouts + symbolic verifier)

Start one or more vLLM servers on consecutive ports:

```bash
uv run vllm serve "${OUTPUT_DIR}/models/<config_hash>/checkpoints/checkpoint-XXXXX" \
  --tokenizer ./data/tokenizer \
  --dtype bfloat16 \
  --port 8000
```

For multi-GPU eval, run one server per GPU on ports `8000, 8001, ...` and pass
`--num-gpus N` to the driver.

Then run the rollout + eval driver:

```bash
uv run rollout_and_evaluate.py \
  --data-file "${DATA_DIR}/test_maze_wilson_astar_seed_multiple.jsonl" \
  --domain maze \
  --grid-size 30 \
  --num-gpus 1 \
  --num-samples 0          # 0 = greedy only; >0 enables sampling pass@N
```

Outputs land in `${OUTPUT_DIR}/rollouts/`:
- `greedy_results_<model>_<dataset>.jsonl` — per-prompt greedy rollout +
  verifier output.
- `sampling_results_<model>_<dataset>.jsonl` — per-sample rollouts (when
  `--num-samples > 0`).
- `accuracies_<model>_<dataset>_samples_<N>.json` — aggregate plan/trace
  accuracy and the trace-invalid-but-plan-valid (ITVP) confusion matrix that
  motivates the paper.

For sokoban: `--domain sokoban --grid-size 7`. To skip the verifier and just
collect rollouts, pass `--no-eval`.

---

## 5. Hyperparameter sweeps (optional)

`run_sweep.py` shards Optuna trials across GPUs against a shared Postgres
study:

```bash
export OPTUNA_DB_URL="postgresql://user:pass@host/db"
export OPTUNA_STUDY_NAME="maze_model_tpe"

uv run src/run_sweep.py --trials 20 --gpus 0,1,2,3
```

To watch progress, launch the optuna-dashboard in a tmux session:

```bash
./scripts/launch_dashboard.sh   # reads OPTUNA_DB_URL from .env
```

---

## Citation

```bibtex
@misc{stechly2025beyondsemantics,
  title  = {Beyond Semantics: The Unreasonable Effectiveness of Reasonless Intermediate Tokens},
  author = {Stechly, Kaya and Valmeekam, Karthik and Gundawar, Atharva and Palod, Vardhan and Kambhampati, Subbarao},
  year   = {2025},
  url    = {https://yochan-lab.github.io/paper_webpages/beyond-sem/}
}
```

(Verify the author list against the project page before publishing.)

---

## License

MIT — see [LICENSE](LICENSE).
