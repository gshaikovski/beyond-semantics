"""
Single-GPU Optuna worker for hyperparameter search. Pair with run_sweep.py to
shard trials across GPUs against a shared Postgres-backed Optuna study.

Required env vars:
  OPTUNA_DB_URL      Postgres URL for the shared study
  OPTUNA_STUDY_NAME  Optional, defaults to 'maze_model_tpe'
  WANDB_API_KEY      For W&B logging
"""
import argparse
import os

import optuna
import wandb
from transformers import AutoConfig, AutoModelForCausalLM, Trainer, TrainingArguments, set_seed

from trainer_utils.data_utils import get_data_collator, get_datasets, get_tokenizer


DEFAULT_SEED = 42


def hp_space(trial):
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 5e-4, log=True),
        "per_device_train_batch_size": trial.suggest_categorical(
            "per_device_train_batch_size", [8, 16, 32]
        ),
        "num_train_epochs": trial.suggest_int("num_train_epochs", 2, 5),
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.3),
    }


def main(trials: int, gpu: int):
    wandb.login()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    set_seed(DEFAULT_SEED)

    storage_url = os.getenv("OPTUNA_DB_URL")
    if not storage_url:
        raise ValueError("OPTUNA_DB_URL must be set to a valid Postgres URL")
    study_name = os.getenv("OPTUNA_STUDY_NAME", "maze_model_tpe")

    data_set = os.environ.get("SWEEP_DATASET", "maze_wilson_astar_seed_multiple")
    data_dir = os.environ.get("DATA_DIR", "./data/datasets")
    init_model_dir = os.environ.get("SWEEP_INIT_MODEL_DIR", "./outputs/models/init")
    output_dir = os.environ.get("OUTPUT_DIR", "./outputs")

    tokenizer = get_tokenizer()
    train_dataset, eval_dataset = get_datasets(tokenizer, data_set, data_dir=data_dir)
    data_collator = get_data_collator(tokenizer)

    def model_init():
        cfg = AutoConfig.from_pretrained(init_model_dir, trust_remote_code=True)
        return AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)

    training_args = TrainingArguments(
        output_dir=os.path.join(output_dir, "sweep", f"gpu{gpu}"),
        eval_strategy="epoch",
        save_strategy="epoch",
        seed=DEFAULT_SEED,
        report_to="wandb",
        run_name=f"sweep-gpu{gpu}",
    )
    trainer = Trainer(
        model_init=model_init,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    trainer.hyperparameter_search(
        backend="optuna",
        n_trials=trials,
        hp_space=hp_space,
        study_name=study_name,
        storage=storage_url,
        load_if_exists=True,
        gc_after_trial=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    main(trials=args.trials, gpu=args.gpu)
