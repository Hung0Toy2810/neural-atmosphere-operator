from __future__ import annotations
import argparse
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import torch
from torch.amp.grad_scaler import GradScaler
from torch.optim import AdamW
from configs.model_config import AtmosphereModelConfig
from configs.pipeline_config import DataPaths
from neural_atmosphere_operator.models.loss import (
    StandardizedTendencyLoss,
    graphcast_channel_weights,
    latitude_weighted_mse,
    standardized_tendency_scale,
)
from neural_atmosphere_operator.pipeline.checkpoint import (
    load_checkpoint,
    restore_training_state,
    save_checkpoint,
)
from neural_atmosphere_operator.pipeline.contracts import (
    validate_global_grid,
    validate_statistics_bundle,
)
from neural_atmosphere_operator.pipeline.dependencies import (
    enforce_checkpoint_runtime,
    validate_supported_runtime,
)
from neural_atmosphere_operator.pipeline.runtime import (
    amp_context,
    build_loader,
    build_model,
    choose_device,
    config_dict,
    dataset_signature,
    model_config_from_dict,
    move_batch,
    save_json,
    seed_everything,
    statistics_signature,
)
from neural_atmosphere_operator.pipeline.schedule import create_warmup_cosine_scheduler


def parse_args():
    parser = argparse.ArgumentParser(description="Train the one-step Stage 1 SFNO")
    parser.add_argument("--data-dir", type=Path, default=DataPaths().root)
    parser.add_argument("--stats-dir", type=Path, default=ROOT / "data/stats")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/stage1")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=7)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--min-learning-rate", type=float, default=1e-06)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.num_workers < 0:
        parser.error(
            "epochs and batch-size must be positive; num-workers cannot be negative"
        )
    if not 0 <= args.min_learning_rate <= args.learning_rate or args.learning_rate <= 0:
        parser.error(
            "Require 0 <= min-learning-rate <= learning-rate and learning-rate > 0"
        )
    if args.warmup_epochs < 0 or args.weight_decay < 0 or args.gradient_clip <= 0:
        parser.error("Invalid warmup, weight decay or gradient clipping")
    return args


@torch.no_grad()
def validate(model, loader, device, amp, criterion, latitudes):
    model.eval()
    loss_sum = mse_sum = 0.0
    count = 0
    for raw in loader:
        batch = move_batch(raw, device)
        with amp_context(device, amp, "bfloat16"):
            prediction = model(batch["input"])
            target = batch["target"][:, 0]
            loss = criterion(prediction, target)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite validation loss")
        size = len(prediction)
        loss_sum += float(loss) * size
        mse_sum += (
            float(latitude_weighted_mse(prediction.float(), target.float(), latitudes))
            * size
        )
        count += size
    if not count:
        raise ValueError("Empty validation split")
    return (loss_sum / count, math.sqrt(mse_sum / count))


def main():
    args = parse_args()
    seed_everything(args.seed)
    torch.use_deterministic_algorithms(args.deterministic)
    device = choose_device(args.device)
    runtime = validate_supported_runtime(device)
    amp = device.type == "cuda" and (not args.no_amp)
    paths = DataPaths(args.data_dir.expanduser().resolve())
    stats = args.stats_dir.expanduser().resolve()
    run = args.run_dir.expanduser().resolve()
    if run.exists() and any(run.iterdir()) and (args.resume is None):
        raise FileExistsError(f"Choose an empty run directory or use --resume: {run}")
    generator = torch.Generator().manual_seed(args.seed)
    datasets = []
    writer: csv.DictWriter[str]
    history_fields: tuple[str, ...] = (
        "epoch",
        "train_loss",
        "validation_loss",
        "validation_rmse",
    )
    try:
        loaders = []
        for split in ("train", "valid"):
            loader, dataset = build_loader(
                paths,
                split,
                batch_size=args.batch_size if split == "train" else 1,
                num_workers=args.num_workers,
                means_path=stats / "means.npy",
                stds_path=stats / "stds.npy",
                generator=generator if split == "train" else None,
                pin_memory=device.type == "cuda",
            )
            datasets.append(dataset)
            loaders.append(loader)
            validate_global_grid(dataset)
        train_data, valid_data = datasets
        if np.datetime64(train_data.last_time) >= np.datetime64(valid_data.first_time):
            raise ValueError("Training and validation periods overlap")
        if train_data.channel_units != valid_data.channel_units or any(
            (not unit.strip() for unit in train_data.channel_units)
        ):
            raise ValueError(
                "Training and validation require matching, non-empty physical units"
            )
        if (
            not np.array_equal(train_data.latitudes, valid_data.latitudes)
            or not np.array_equal(train_data.longitudes, valid_data.longitudes)
            or train_data.cadence_hours != valid_data.cadence_hours
        ):
            raise ValueError("Training and validation grids or time cadence differ")
        statistic_paths = dict(
            means=stats / "means.npy",
            stds=stats / "stds.npy",
            climatology=stats / "time_means.npy",
            time_diff_stds=stats / "time_diff_stds_dt1.npy",
        )
        validate_statistics_bundle(train_data, statistic_paths, 1)
        if train_data.cadence_hours != 6:
            raise ValueError("Stage 1 requires a six-hour dataset")
        scale = standardized_tendency_scale(
            np.load(statistic_paths["stds"]), np.load(statistic_paths["time_diff_stds"])
        )
        config = AtmosphereModelConfig(
            img_size=train_data.spatial_shape, tendency_scale=tuple(scale.tolist())
        )
        model = build_model(config, device)
        latitudes = torch.as_tensor(train_data.latitudes, device=device)
        criterion = StandardizedTendencyLoss(
            scale, graphcast_channel_weights(train_data.channel_names), latitudes
        ).to(device)
        optimizer = AdamW(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.95),
        )
        total_updates = len(loaders[0]) * args.epochs
        scheduler = create_warmup_cosine_scheduler(
            optimizer,
            total_updates=total_updates,
            warmup_updates=min(len(loaders[0]) * args.warmup_epochs, total_updates - 1),
            warmup_start_factor=0.1,
            min_learning_rate=args.min_learning_rate,
            base_learning_rate=args.learning_rate,
        )
        scaler = GradScaler(device.type, enabled=False)
        training = {
            key: value
            for key, value in vars(args).items()
            if key not in {"resume", "run_dir", "data_dir", "stats_dir"}
        }
        training.update(
            time_step=1,
            history=0,
            rollout_steps=1,
            channel_weighting="graphcast",
            amp_dtype="bfloat16",
            amp_enabled=amp,
            data_signature={
                "train": dataset_signature(train_data),
                "valid": dataset_signature(valid_data),
                **{
                    key: statistics_signature(path)
                    for key, path in statistic_paths.items()
                },
            },
        )
        start_epoch = completed_updates = 0
        best_loss = float("inf")
        if args.resume is not None:
            saved = load_checkpoint(args.resume.expanduser().resolve(), device)
            enforce_checkpoint_runtime(saved, runtime)
            if (
                model_config_from_dict(saved["model_config"]) != config
                or saved["training_config"] != training
            ):
                raise ValueError(
                    "Resume requires the same architecture, dataset and training settings"
                )
            restore_training_state(
                saved,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                train_generator=generator,
            )
            start_epoch = int(saved["epoch"]) + 1
            completed_updates = int(saved["completed_updates"])
            best_loss = float(saved["best_validation_loss"])
            del saved
        if start_epoch >= args.epochs:
            raise ValueError("Checkpoint already reached the requested epoch count")
        run.mkdir(parents=True, exist_ok=True)
        save_json(
            run / "config.json",
            dict(model=config_dict(config), training=training, runtime=runtime),
        )
        ledger = run / "history.csv"
        if ledger.exists():
            with ledger.open(newline="") as handle:
                rows = [
                    row
                    for row in csv.DictReader(handle)
                    if int(row["epoch"]) <= start_epoch
                ]
            with ledger.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=history_fields)
                writer.writeheader()
                writer.writerows(rows)
        for epoch in range(start_epoch, args.epochs):
            model.train()
            loss_sum = count = 0
            for index, raw in enumerate(loaders[0], 1):
                batch = move_batch(raw, device)
                optimizer.zero_grad(set_to_none=True)
                with amp_context(device, amp, "bfloat16"):
                    loss = criterion(model(batch["input"]), batch["target"][:, 0])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.gradient_clip, error_if_nonfinite=True
                )
                optimizer.step()
                scheduler.step()
                completed_updates += 1
                size = len(batch["input"])
                loss_sum += float(loss.detach()) * size
                count += size
                if index % 100 == 0:
                    print(
                        f"Epoch {epoch + 1} batch {index}/{len(loaders[0])} loss={float(loss.detach()):.6g}",
                        flush=True,
                    )
            valid_loss, rmse = validate(
                model, loaders[1], device, amp, criterion, latitudes
            )
            improved = valid_loss < best_loss
            best_loss = min(best_loss, valid_loss)
            for filename in ("last.pt", "best.pt") if improved else ("last.pt",):
                save_checkpoint(
                    run / filename,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    train_generator=generator,
                    epoch=epoch,
                    completed_updates=completed_updates,
                    best_validation_loss=best_loss,
                    epochs_without_improvement=0,
                    early_stopped=False,
                    model_config=config_dict(config),
                    training_config=training,
                )
            exists = ledger.exists()
            with ledger.open("a", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=history_fields)
                if not exists:
                    writer.writeheader()
                writer.writerow(
                    dict(
                        epoch=epoch + 1,
                        train_loss=loss_sum / count,
                        validation_loss=valid_loss,
                        validation_rmse=rmse,
                    )
                )
            print(
                f"Epoch {epoch + 1}: train={loss_sum / count:.6g}, valid={valid_loss:.6g}, RMSE={rmse:.6g}",
                flush=True,
            )
    finally:
        for dataset in datasets:
            dataset.close()


if __name__ == "__main__":
    main()
