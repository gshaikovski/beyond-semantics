"""
Configuration utilities: load, override, hash, and directory management.
"""
import argparse
import json
import os
import subprocess
import hashlib

def load_default_config(path: str) -> dict:
    """
    Load the default JSON config from path.
    """
    with open(path, 'r') as f:
        return json.load(f)

def override_config_with_cli(config: dict, args: argparse.Namespace) -> dict:
    """
    Override config entries with CLI args where provided.
    """
    if getattr(args, 'data_set', None) is not None:
        config['data_set'] = args.data_set
    if getattr(args, 'train_seed', None) is not None:
        config['train_seed'] = args.train_seed
    if getattr(args, 'init_seed', None) is not None:
        config['init_seed'] = args.init_seed
    if getattr(args, 'num_train_epochs', None) is not None:
        config['num_train_epochs'] = args.num_train_epochs
        config.pop('max_steps', None)
    if getattr(args, 'max_steps', None) is not None:
        config['max_steps'] = args.max_steps
        config.pop('num_train_epochs', None)
    if getattr(args, 'effective_train_batch_size', None) is not None:
        config['effective_train_batch_size'] = args.effective_train_batch_size
    if getattr(args, 'effective_eval_batch_size', None) is not None:
        config['effective_eval_batch_size'] = args.effective_eval_batch_size
    if getattr(args, 'weight_decay', None) is not None:
        config['weight_decay'] = args.weight_decay
    return config

def ensure_git_clean(allow_tmp: bool) -> str:
    """
    Return the current HEAD commit hash. If `allow_tmp` is False, fail when the
    working tree is dirty so runs are reproducible from a known commit. When
    not in a git repo at all, return "no-git" (only allowed with allow_tmp).
    """
    try:
        status = subprocess.check_output(
            ['git', 'status', '--porcelain'], stderr=subprocess.DEVNULL
        ).decode().strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        if allow_tmp:
            return "no-git"
        raise RuntimeError(
            "Not a git repository. Run `git init && git add . && git commit -m 'init'` "
            "before training, or pass --tmp to bypass this check."
        )

    if not allow_tmp and status:
        raise RuntimeError(
            "Git working directory is dirty. Commit or stash changes before training, "
            "or pass --tmp to bypass."
        )
    return subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip()

def compute_config_hash(config: dict, tmp: bool) -> str:
    """
    Compute SHA-256 over stable JSON representation of config.
    Append '-tmp' if tmp is True.
    """
    config_str = json.dumps(config, sort_keys=True, separators=(',', ':'))
    hash_val = hashlib.sha256(config_str.encode()).hexdigest()
    return f"{hash_val}-tmp" if tmp else hash_val

def write_config_file(config: dict, path: str) -> None:
    """
    Write config dict as pretty-printed JSON to path.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(config, f, indent=2)

def create_output_dirs(base_dir: str) -> None:
    """
    Create checkpoints/, final_model/, and rollouts/ under base_dir.
    """
    for sub in ('checkpoints', 'final_model', 'rollouts'):
        os.makedirs(os.path.join(base_dir, sub), exist_ok=True)

def sanitize_run_name(name: str) -> str:
    r"""Replace WandB-forbidden characters (/ \ # ? % :) in run names with underscores."""
    import re
    return re.sub(r'[\/\\#\?%:]', '_', name)