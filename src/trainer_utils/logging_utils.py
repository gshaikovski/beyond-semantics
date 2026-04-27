import time
from transformers import TrainerCallback

class LogStepTimeCallback(TrainerCallback):
    def on_step_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        duration = time.time() - self.start_time
        try:
            import wandb
            wandb.log({"train/step_duration": duration}, step=state.global_step)
        except ImportError:
            pass  # wandb is not installed or not initialized
