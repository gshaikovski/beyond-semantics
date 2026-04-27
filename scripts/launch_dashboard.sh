#!/bin/bash

# Script to launch Optuna Dashboard in a detached tmux session

SESSION_NAME="optuna_dashboard"
ENV_FILE=".env"
DB_URL_VAR="OPTUNA_DB_URL"
HOST="0.0.0.0"
PORT="8080"

# --- Pre-checks ---

# Check if tmux is installed
if ! command -v tmux &> /dev/null; then
    echo "Error: tmux is not installed. Please install tmux first."
    exit 1
fi

# Check if .env file exists in the current directory
if [ ! -f "$ENV_FILE" ]; then
    echo "Error: $ENV_FILE file not found in the current directory."
    echo "Please create it according to the documentation (e.g., human_docs/optuna_debug.md)."
    exit 1
fi

# --- Environment Setup ---

# Extract DB URL from .env file
# Using grep and cut to avoid sourcing the whole file
OPTUNA_DB_URL=$(grep "^${DB_URL_VAR}=" "$ENV_FILE" | cut -d '"' -f 2)

# Check if DB URL was extracted successfully
if [ -z "$OPTUNA_DB_URL" ]; then
    echo "Error: Could not extract $DB_URL_VAR from $ENV_FILE."
    echo "Ensure it's formatted correctly (e.g., OPTUNA_DB_URL=\"postgresql://...\")"
    exit 1
fi

# Export the variable so the command run by tmux inherits it
export OPTUNA_DB_URL

# --- Tmux Launch ---

echo "Attempting to launch Optuna Dashboard in tmux session '$SESSION_NAME'..."

# Kill existing session with the same name, if any (ensures clean start)
tmux kill-session -t "$SESSION_NAME" &> /dev/null

# Create new detached tmux session running the dashboard command
# The exported OPTUNA_DB_URL variable will be accessible inside the command
tmux new-session -d -s "$SESSION_NAME" "optuna-dashboard $OPTUNA_DB_URL --host $HOST --port $PORT"

# Check if tmux session was created successfully
if [ $? -eq 0 ]; then
    echo "-----------------------------------------------------"
    echo "Success! Optuna Dashboard is running in tmux session:"
    echo "$SESSION_NAME"
    echo "-----------------------------------------------------"
    echo "Dashboard should be accessible at: http://$HOST:$PORT"
    echo "(If running on a remote machine, use its public/network IP instead of $HOST)"
    echo ""
    echo "To view the dashboard's output or interact with it, run:"
    echo "  tmux attach -t $SESSION_NAME"
    echo ""
    echo "To stop the dashboard (kill the session), run:"
    echo "  tmux kill-session -t $SESSION_NAME"
    echo "-----------------------------------------------------"
else
    echo "Error: Failed to create tmux session '$SESSION_NAME'."
    echo "Troubleshooting tips:"
    echo " - Ensure optuna-dashboard is installed and working (try running it manually)."
    echo " - Check if the extracted OPTUNA_DB_URL is correct: $OPTUNA_DB_URL"
    echo " - Check tmux installation and permissions."
    exit 1
fi

exit 0 