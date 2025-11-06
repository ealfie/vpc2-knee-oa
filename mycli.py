import os
import logging
import wandb

import torch

from lightning.pytorch.cli import LightningCLI
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor

from classifier import TimmClassifierFineTuner
from knee_data import KneeXrayDataModule

from gradcam import create_gradcam_callback
from metrics_callback import MetricsLoggerCallback  # keep your unified metrics+confmat callback

torch.set_float32_matmul_precision("medium")  # or "high"

logger = logging.getLogger('trainer')


class MyCLI(LightningCLI):
    def __init__(self):
        super().__init__(
            model_class=TimmClassifierFineTuner,
            datamodule_class=KneeXrayDataModule,
            trainer_defaults={
                "max_epochs": 100,
                "accelerator": "auto",
                "devices": "auto",
                "precision": 16,
                "enable_progress_bar": True,
                "log_every_n_steps": 8,
            },
            save_config_kwargs={"overwrite": True},
            run=False,  # IMPORTANT: do not auto-run; we will call fit/test manually
        )

    def _add_early_stopping(self):
        early_stopping = EarlyStopping(
            monitor="val/loss",
            patience=15,
            mode="min",
            verbose=True,
        )
        self.trainer.callbacks.extend([early_stopping])  # type: ignore

    def _add_checkpoint_cb(self):
        # requires a W&B run-bound logger to be already attached to trainer
        exp_name = getattr(getattr(self.trainer, "logger", None), "experiment", None)
        run_name = getattr(exp_name, "name", "run")
        checkpoint_cb = ModelCheckpoint(
            dirpath=os.path.join("checkpoints", run_name),
            filename="epoch-{epoch:02d}",
            monitor="val/loss",
            mode="min",
            save_top_k=1,
            save_last=False,
            auto_insert_metric_name=False,
            verbose=True,
        )
        self.trainer.callbacks.append(checkpoint_cb)  # type: ignore


def main():
    cli = MyCLI()  # parsed, objects instantiated, but not run

    # ---- TRAIN RUN (manual) ----
    with wandb.init(project="knee-oa", group="timm", job_type="train") as train_run:
        # Bind Lightning to this exact W&B run
        train_logger = WandbLogger(experiment=train_run)
        cli.trainer.logger = train_logger  # type: ignore

        # Log full resolved CLI config (includes model/data/trainer)
        train_logger.experiment.config.update(cli.config.as_dict(), allow_val_change=True)

        # Add callbacks that depend on logger being present
        cli._add_early_stopping()
        cli._add_checkpoint_cb()

        lr_monitor = LearningRateMonitor(logging_interval='step')
        cli.trainer.callbacks.append(lr_monitor)  # type: ignore

        gradcam_cb = create_gradcam_callback(cli.model, num_classes=getattr(cli.model, "num_classes", 5), num_samples=32, log_val=True)
        cli.trainer.callbacks.append(gradcam_cb)  # type: ignore

        metrics_cb = MetricsLoggerCallback(
            num_classes=cli.config.model.num_classes,
            disease_threshold=3,
        )
        cli.trainer.callbacks.append(metrics_cb)  # type: ignore

        # Fit
        cli.trainer.fit(cli.model, datamodule=cli.datamodule)

        # Extract best checkpoint info for later test
        best_ckpt = None
        for cb in cli.trainer.callbacks:
            if isinstance(cb, ModelCheckpoint) and getattr(cb, "best_model_path", None):
                best_ckpt = cb.best_model_path
                break
        else:
            raise ValueError("No ModelCheckpoint callback found; cannot determine best checkpoint for testing.")

        # Snapshot details for the test run
        train_meta = {
            "project": train_run.project,
            "group": train_run.group,
            "name": train_run.name,
            "id": train_run.id,
            "best_ckpt": best_ckpt if (best_ckpt and os.path.exists(best_ckpt)) else "best",
        }

    # ---- TEST RUN (manual, new W&B context) ----
    with wandb.init(
        project=train_meta["project"],
        group=train_meta["group"],
        job_type="evaluation",
        name=f'eval-{train_meta["name"]}' if train_meta["name"] else None,
    ) as test_run:
        test_logger = WandbLogger(experiment=test_run)
        cli.trainer.logger = test_logger  # type: ignore

        # Log config and link back to training run
        test_logger.experiment.config.update(cli.config.as_dict(), allow_val_change=True)
        test_logger.experiment.config.update(
            {"source_train_run_id": train_meta["id"], "test_ckpt_path": train_meta["best_ckpt"]},
            allow_val_change=True,
        )

        # Run evaluation on test set with best checkpoint
        cli.trainer.test(cli.model, datamodule=cli.datamodule, ckpt_path=train_meta["best_ckpt"])


if __name__ == "__main__":
    import coloredlogs
    coloredlogs.install(level="INFO")
    main()
