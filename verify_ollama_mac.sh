#!/usr/bin/env bash
# verify_ollama_mac.sh
#
# Run this on the Mac (M5 Max) itself, from the repo root:
#   chmod +x verify_ollama_mac.sh
#   ./verify_ollama_mac.sh
#
# It checks whether Ollama runs natively on this machine, whether the
# project's fine-tuned model (if already built) loads and responds, and
# whether Apple Silicon GPU (Metal) acceleration is being used. Everything
# is appended to ollama_verification_log.txt in this folder so Claude can
# read it back in the next session.
#
# Nothing here trains or modifies models — it only inspects/exercises what
# is already installed.

set -uo pipefail

LOG_FILE="ollama_verification_log.txt"
MODEL_NAME="${1:-our-house-qwen3-0.6b}"

section() {
  echo "" | tee -a "$LOG_FILE"
  echo "=== $1 ===" | tee -a "$LOG_FILE"
}

run() {
  echo "\$ $*" | tee -a "$LOG_FILE"
  eval "$@" >>"$LOG_FILE" 2>&1
  echo "(exit code: $?)" | tee -a "$LOG_FILE"
}

echo "Ollama/Mac verification run: $(date)" > "$LOG_FILE"

section "Hardware / OS"
run "uname -a"
run "sysctl -n machdep.cpu.brand_string"
run "system_profiler SPHardwareDataType | grep -E 'Chip|Memory|Model Name'"

section "Ollama install"
run "command -v ollama"
run "ollama --version"

section "Is the Ollama server running?"
run "curl -s -m 5 http://localhost:11434/api/version"
run "curl -s -m 5 http://localhost:11499/api/version"

section "Models registered in Ollama"
run "ollama list"

section "Currently loaded models (shows CPU vs GPU split)"
run "ollama ps"

section "Project model presence check"
if ollama list 2>/dev/null | grep -q "$MODEL_NAME"; then
  echo "Found model '$MODEL_NAME' in Ollama." | tee -a "$LOG_FILE"

  section "Sample inference timing for '$MODEL_NAME'"
  run "time ollama run $MODEL_NAME 'When did we replace the downstairs AC unit?' --verbose"

  section "Loaded model GPU/CPU split after inference"
  run "ollama ps"
else
  echo "Model '$MODEL_NAME' was NOT found in 'ollama list'." | tee -a "$LOG_FILE"
  echo "This means the fine-tuning pipeline hasn't been run on this machine yet," | tee -a "$LOG_FILE"
  echo "or the GGUF model needs to be pulled/built before inference can be tested." | tee -a "$LOG_FILE"
fi

section "Python / MLX availability (for future MLX work, not required for this test)"
run "python3 --version"
run "python3 -c 'import platform; print(platform.machine())'"
run "pip3 show mlx 2>&1 | head -5"
run "pip3 show mlx-lm 2>&1 | head -5"

section "Done"
echo "Full results written to: $(pwd)/$LOG_FILE" | tee -a "$LOG_FILE"
echo "Share this file with Claude (or just say 'done') to continue." | tee -a "$LOG_FILE"
