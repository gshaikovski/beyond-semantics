#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

# Build the custom tokenizer and the initial model checkpoint used by the SFT trainer.
# Override defaults via env vars:
#   DOMAIN          maze | sokoban   (default: maze)
#   WIDTH, HEIGHT   grid dimensions  (default: 30 for maze, 7 for sokoban)
#   BASE_MODEL      HF model id      (default: Qwen/Qwen2.5-0.5B)
#   MAX_POS_EMB     context length   (default: 4096)
#   OUTPUT_DIR      where the init model is written (default: ./outputs)
#   TOKENIZER_DIR   where the tokenizer is written  (default: ./data/tokenizer)

DOMAIN="${DOMAIN:-maze}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-0.5B}"
MAX_POS_EMB="${MAX_POS_EMB:-4096}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs}"
TOKENIZER_DIR="${TOKENIZER_DIR:-./data/tokenizer}"

if [ "$DOMAIN" = "maze" ]; then
  WIDTH="${WIDTH:-30}"
  HEIGHT="${HEIGHT:-30}"
  TOKENIZER_SCRIPT="src/tokenizer_utils/maze_tokenizer.py"
  TOKENIZER_ARGS=(--width "$WIDTH" --height "$HEIGHT" --tokenizer_save_dir "$TOKENIZER_DIR")
elif [ "$DOMAIN" = "sokoban" ]; then
  WIDTH="${WIDTH:-7}"
  HEIGHT="${HEIGHT:-7}"
  BOX_COUNT="${BOX_COUNT:-2}"
  TOKENIZER_SCRIPT="src/tokenizer_utils/sokoban_tokenizer.py"
  TOKENIZER_ARGS=(--width "$WIDTH" --height "$HEIGHT" --box_count "$BOX_COUNT" --tokenizer_save_dir "$TOKENIZER_DIR")
else
  echo "Error: DOMAIN must be 'maze' or 'sokoban' (got '$DOMAIN')."
  exit 1
fi

if ! command -v uv &> /dev/null; then
  echo "Error: 'uv' is not installed. Install via 'pipx install uv' or see https://docs.astral.sh/uv/."
  exit 1
fi

if [ -f "$TOKENIZER_DIR/tokenizer.json" ]; then
  echo "Tokenizer already exists at $TOKENIZER_DIR. Skipping tokenizer build."
else
  echo "Building $DOMAIN tokenizer (${WIDTH}x${HEIGHT})..."
  uv run "$TOKENIZER_SCRIPT" "${TOKENIZER_ARGS[@]}"
fi

# Sanitize model name for path (Qwen/Qwen2.5-0.5B -> qwen2.5-0.5b)
MODEL_TAG=$(echo "$BASE_MODEL" | awk -F/ '{print tolower($NF)}')
MODEL_DIR="$OUTPUT_DIR/models/init$MODEL_TAG"

if [ -f "$MODEL_DIR/model.safetensors" ] || [ -f "$MODEL_DIR/pytorch_model.bin" ]; then
  echo "Init model already exists in $MODEL_DIR. Skipping model build."
else
  echo "Building init model from $BASE_MODEL into $MODEL_DIR ..."
  uv run src/model.py \
    --tokenizer_dir "$TOKENIZER_DIR" \
    --model_path "$BASE_MODEL" \
    --model_save_dir "$MODEL_DIR" \
    --max_position_embeddings "$MAX_POS_EMB"
fi

echo
echo "Setup complete."
echo "  Tokenizer: $TOKENIZER_DIR"
echo "  Init model: $MODEL_DIR"
echo "  Pass --model_name $MODEL_TAG to src/sft_trainer.py to use this model."
