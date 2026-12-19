from __future__ import annotations
import argparse
import calendar
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
import random
import sys
import threading
import time

os.environ["GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT"] = "false"
import numpy as np
from numpy.typing import NDArray
import torch
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from neural_atmosphere_operator.pipeline import evaluation as monthly
from neural_atmosphere_operator.pipeline.checkpoint import load_checkpoint
from neural_atmosphere_operator.pipeline.dependencies import (
    checkpoint_runtime_mismatches,
)
from neural_atmosphere_operator.pipeline.dependencies import validate_supported_runtime
from neural_atmosphere_operator.pipeline.metrics import LeadMetricAccumulator
from neural_atmosphere_operator.pipeline.metrics import channel_stds_tensor
from neural_atmosphere_operator.pipeline.metrics import normalized_climatology_tensor
from neural_atmosphere_operator.pipeline.runtime import build_model
from neural_atmosphere_operator.pipeline.runtime import choose_device
from neural_atmosphere_operator.pipeline.runtime import model_config_from_dict
from configs.download_data_config import (
    DEFAULT_ZARR_URL,
    SURFACE_VARIABLES,
    PRESSURE_VARIABLES,
    AVAILABLE_PRESSURE_LEVELS,
    channel_names,
)
from neural_atmosphere_operator.models.loss import (
    StandardizedTendencyLoss,
    graphcast_channel_weights,
)

ROOT = monthly.SUBMISSION_ROOT
import download

LEADS = (1, 2, 4, 12, 20, 28)
METHODS = ("model", "persistence", "training_climatology")


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def conservative_low_memory(values, latitude_rows):
    if values.shape[-2:] != (721, 1440):
        raise ValueError("Expected native 721x1440 grid")
    longitude = np.array(values[..., ::2], copy=True)
    longitude *= 0.5
    longitude[..., 1:] += 0.25 * values[..., 1:-1:2]
    longitude[..., 0] += 0.25 * values[..., -1]
    longitude += 0.25 * values[..., 1::2]
    output = np.empty((*values.shape[:-2], 361, 720), dtype=np.float32)
    for index, (indices, weights) in enumerate(latitude_rows):
        output[..., index, :] = np.sum(
            longitude[..., indices, :]
            * weights.reshape(*[1] * (values.ndim - 2), -1, 1),
            axis=-2,
        )
    return output


class RemoteStates:

    def __init__(self, source, means, stds, local_paths=(), workers=5):
        self.source, self.means, self.stds = (source, means, stds)
        self.cache = OrderedDict()
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.lock = threading.Lock()
        self.rows = download._latitude_overlap_weights(
            source.latitude.values, np.linspace(90, -90, 361, dtype=np.float32)
        )
        self.reads = 0
        self.local_sources = []
        for path in local_paths:
            local = xr.open_dataset(
                str(path), engine="zarr", consolidated=True, chunks=None
            )
            if (
                local.attrs.get("source") != DEFAULT_ZARR_URL
                or local.attrs.get("regridding_version") != download.REGRIDDING_VERSION
                or local.attrs.get("regridding") != download.REGRIDDING_METHOD
                or (tuple(map(str, local.channel.values)) != channel_names())
                or (
                    not np.array_equal(local.latitude.values, np.linspace(90, -90, 361))
                )
                or (not np.array_equal(local.longitude.values, np.arange(720) * 0.5))
                or (
                    set(local.state.dims)
                    != {"time", "channel", "latitude", "longitude"}
                )
            ):
                raise ValueError(f"Unaudited local state transport: {path}")
            local_times = local.time.values.astype("datetime64[ns]")
            if not np.all(np.diff(local_times) == np.timedelta64(6, "h")):
                raise ValueError(f"Irregular local shard: {path}")
            if any(
                (
                    not (local_times[-1] < first or local_times[0] > last)
                    for first, last, _, _ in self.local_sources
                )
            ):
                raise ValueError("Overlapping local transport shards")
            self.local_sources.append(
                (local_times[0], local_times[-1], local, Path(path))
            )

    def field(self, item) -> NDArray[np.float32]:
        name, timestamp = item
        attempt = 0
        while True:
            try:
                field = self.source[name].sel(time=timestamp)
                if name in PRESSURE_VARIABLES:
                    field = field.sel(level=list(AVAILABLE_PRESSURE_LEVELS)).transpose(
                        "level", "latitude", "longitude"
                    )
                else:
                    field = field.transpose("latitude", "longitude")
                raw = np.asarray(field.values, dtype=np.float32)
                if not np.isfinite(raw).all():
                    raise FloatingPointError(f"Nonfinite source {name} {timestamp}")
                return conservative_low_memory(raw, self.rows)
            except Exception as error:
                print(
                    f"Fetch retry {attempt + 1}/6 {timestamp} {name}: {error}",
                    flush=True,
                )
                if attempt == 5:
                    raise
                time.sleep(min(2**attempt, 30))
                attempt += 1

    def get(self, timestamp):
        key = str(timestamp)
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
        begin = time.monotonic()
        owning = [
            local
            for first, last, local, _ in self.local_sources
            if first <= timestamp <= last
        ]
        if owning:
            raw = np.asarray(
                owning[0]
                .state.sel(time=timestamp)
                .transpose("channel", "latitude", "longitude")
                .values,
                dtype=np.float32,
            )
            transport = "existing local shard"
        else:
            fields = list(
                self.pool.map(
                    self.field,
                    [(n, timestamp) for n in SURFACE_VARIABLES + PRESSURE_VARIABLES],
                )
            )
            raw = np.concatenate(
                [f[None] if f.ndim == 2 else f for f in fields], axis=0
            )
            transport = "remote source"
        values = np.ascontiguousarray((raw - self.means) / self.stds, dtype=np.float32)
        if values.shape != (71, 361, 720) or not np.isfinite(values).all():
            raise ValueError("Invalid normalized remote state")
        with self.lock:
            self.cache[key] = values
            while len(self.cache) > 8:
                self.cache.popitem(last=False)
            self.reads += 1
        print(
            f"Streamed {timestamp} ({transport}): {time.monotonic() - begin:.1f}s; RAM cache {len(self.cache)}/8 states",
            flush=True,
        )
        return values


def write_tables(directory, accumulators, names, units, objective_sums):
    all_rows, priority, aggregate = ([], [], [])
    for method in METHODS:
        for lead in LEADS:
            acc = accumulators[method][lead]
            rows = acc.channel_results(lead, names, 6, units)
            all_rows.extend(
                (
                    {"method": method, **row, "initializations": acc.samples}
                    for row in rows
                )
            )
            aggregate.append(
                {
                    "method": method,
                    **acc.result(lead),
                    "objective_loss": (
                        objective_sums[lead] / acc.samples
                        if method == "model"
                        else float("nan")
                    ),
                }
            )
            lookup = {row["variable"]: row for row in rows}
            for label, (channel, scale, unit) in monthly.DISPLAY_CHANNELS.items():
                row = lookup[channel]
                priority.append(
                    dict(
                        method=method,
                        lead_hours=lead * 6,
                        variable=label,
                        unit=unit,
                        rmse=row["physical_rmse"] * scale,
                        acc=row["normalized_acc"],
                        bias=row["physical_bias"] * scale,
                        spatial_variance_ratio=row["spatial_variance_ratio"],
                        initializations=acc.samples,
                        acc_valid_initializations=row["acc_valid_initializations"],
                    )
                )
    base = {
        (r["lead_hours"], r["variable"]): r
        for r in priority
        if r["method"] == "persistence"
    }
    for row in priority:
        ref = base[row["lead_hours"], row["variable"]]["rmse"]
        row["skill_vs_persistence_percent"] = (
            100 * (1 - (row["rmse"] / ref) ** 2) if ref > 0 else float("nan")
        )
    monthly.write_csv(directory / "metrics_all_channels.csv", all_rows)
    monthly.write_csv(directory / "metrics_priority.csv", priority)
    monthly.write_csv(directory / "metrics_aggregate.csv", aggregate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results/rerun_stage1"
    )
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/best.pt")
    parser.add_argument("--stats-dir", type=Path, default=ROOT / "data/stats")
    parser.add_argument(
        "--one-month",
        action="store_true",
        help="Exit successfully after one pending month to release device memory",
    )
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--months", nargs="+", help="Optional explicit YYYY-MM months")
    parser.add_argument(
        "--local-data",
        type=Path,
        nargs="*",
        default=[],
        help="Optional pre-existing audited regridded shards; remote fallback, no new raw storage",
    )
    parser.add_argument("--download-workers", type=int, default=5)
    args = parser.parse_args()
    args.stats_dir = args.stats_dir.expanduser().resolve()
    if args.samples < 1:
        raise ValueError("samples must be positive")
    if args.download_workers < 1:
        raise ValueError("download-workers must be positive")
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    print("Opening remote ERA5 metadata (no disk cache)", flush=True)
    source = xr.open_dataset(
        DEFAULT_ZARR_URL,
        engine="zarr",
        storage_options={"token": "anon", "requests_timeout": 120},
        consolidated=True,
        chunks=None,
    )
    download.validate_source_channels(source)
    if not (
        np.array_equal(source.latitude.values, np.linspace(90, -90, 721))
        and np.array_equal(source.longitude.values, np.arange(1440) * 0.25)
    ):
        raise ValueError("Unexpected native source grid/order")
    times = np.asarray(source.time.values).astype("datetime64[ns]")
    last = times[-1]
    latest = int(str(last)[:4])
    while np.datetime64(f"{latest}-10-31T18:00:00", "ns") > last:
        latest -= 1
    months = args.months or [
        "2020-01",
        "2020-04",
        "2020-07",
        "2020-10",
        "2022-01",
        "2022-04",
        "2022-07",
        "2022-10",
    ]
    checkpoint_path = args.checkpoint.expanduser().resolve()
    print(f"Source {times[0]} .. {last}; selected months {months}", flush=True)
    contract = dict(
        version=1,
        source=DEFAULT_ZARR_URL,
        source_first=str(times[0]),
        source_last=str(last),
        latest_four_season_year=latest,
        months=months,
        samples_per_month=args.samples,
        lead_steps=list(LEADS),
        seed=42,
        checkpoint_sha256=monthly.sha256(checkpoint_path),
        raw_disk_cache=False,
        statistics_sha256={
            name: monthly.sha256(args.stats_dir / name)
            for name in (
                "means.npy",
                "stds.npy",
                "time_means.npy",
                "time_diff_stds_dt1.npy",
            )
        },
        acc="mean per-initialization spatial ACC, training-only long-term climatology",
        regridding=download.REGRIDDING_METHOD,
        grid=[361, 720],
        channels=list(channel_names()),
    )
    contract.update(stage=1, history_states=1)
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != contract:
        raise ValueError("Output protocol mismatch; use another directory")
    atomic_json(protocol_path, contract)
    device = choose_device(args.device)
    checkpoint = load_checkpoint(checkpoint_path, torch.device("cpu"))
    signatures = checkpoint.get("training_config", {}).get("data_signature", {})
    for name, filename in {
        "means": "means.npy",
        "stds": "stds.npy",
        "climatology": "time_means.npy",
        "time_diff_stds": "time_diff_stds_dt1.npy",
    }.items():
        expected = signatures.get(name, {}).get("sha256")
        if expected is None or monthly.sha256(args.stats_dir / filename) != expected:
            raise ValueError(f"Statistics do not match the checkpoint: {filename}")
    config = model_config_from_dict(checkpoint["model_config"])
    if (
        config.img_size != (361, 720)
        or config.in_channels != 71
        or config.out_channels != 71
    ):
        raise ValueError("Unexpected Stage 1 model contract")
    if checkpoint.get("training_config", {}).get("time_step", 1) != 1:
        raise ValueError("Expected 6-hour checkpoint")
    if (
        checkpoint.get("training_config", {}).get("channel_weighting", "graphcast")
        != "graphcast"
    ):
        raise ValueError("Unexpected checkpoint objective weighting")
    runtime = validate_supported_runtime(device)
    atomic_json(output / "runtime.json", runtime)
    differences = checkpoint_runtime_mismatches(checkpoint.get("runtime", {}), runtime)
    model = build_model(config, device)
    model.load_state_dict(checkpoint["model_state"])
    del checkpoint
    gc.collect()
    model.eval()
    stats = args.stats_dir.expanduser().resolve()
    means, stds = (np.load(stats / "means.npy"), np.load(stats / "stds.npy"))
    climate = normalized_climatology_tensor(
        np.load(stats / "time_means.npy"), means, stds, device
    )
    channel_stds = channel_stds_tensor(stds, device)
    latitudes = torch.as_tensor(
        np.linspace(90, -90, 361, dtype=np.float32), device=device
    )
    if config.tendency_scale is None:
        raise ValueError("Checkpoint is missing tendency scaling")
    objective = StandardizedTendencyLoss(
        tendency_scale=config.tendency_scale,
        channel_weights=graphcast_channel_weights(channel_names()),
        latitudes=latitudes,
    ).to(device)
    reader = RemoteStates(
        source,
        means.reshape(71, 1, 1),
        stds.reshape(71, 1, 1),
        args.local_data,
        args.download_workers,
    )
    if args.local_data:
        atomic_json(
            output / "local_transport.json",
            dict(
                note="Pre-existing regridded data used only as a transport optimization; no new raw data saved.",
                shards=[
                    dict(
                        name=path.name,
                        first=str(first),
                        last=str(last),
                        metadata_sha256=monthly.sha256(path / ".zmetadata"),
                    )
                    for first, last, _, path in reader.local_sources
                ],
            ),
        )
    prefetch_pool = ThreadPoolExecutor(max_workers=2)
    units = tuple(
        (str(source[n.split("@")[0]].attrs.get("units", "")) for n in channel_names())
    )
    for month in months:
        directory = output / month
        directory.mkdir(exist_ok=True)
        status_path = directory / "progress.json"
        if status_path.exists() and json.loads(status_path.read_text()).get("complete"):
            print(f"Skip completed {month}", flush=True)
            continue
        year, mon = map(int, month.split("-"))
        month_times = np.arange(
            np.datetime64(month + "-01T00", "ns"),
            np.datetime64(
                f"{year:04d}-{mon:02d}-{calendar.monthrange(year, mon)[1]:02d}T18", "ns"
            )
            + np.timedelta64(6, "h"),
            np.timedelta64(6, "h"),
        )
        if not np.isin(month_times, times).all():
            raise ValueError(f"Incomplete source month {month}")
        selected = monthly.choose_indices(
            len(month_times) - 1 - max(LEADS), args.samples
        )
        initializations = [str(month_times[i + 1]) for i in selected]
        accumulators = {
            method: {lead: LeadMetricAccumulator() for lead in LEADS}
            for method in METHODS
        }
        objective_sums = {lead: 0.0 for lead in LEADS}
        completed = 0
        reduction_path = directory / "reductions.npz"
        if reduction_path.exists():
            with np.load(reduction_path, allow_pickle=False) as saved:
                completed = int(saved["completed"])
                for method in METHODS:
                    for lead in LEADS:
                        accumulator = accumulators[method][lead]
                        accumulator.samples = completed
                        accumulator._totals = torch.from_numpy(
                            saved[f"{method}_{lead}"].copy()
                        ).to(device)
                objective_sums = {
                    lead: float(saved[f"objective_{lead}"]) for lead in LEADS
                }
        begin = time.monotonic()
        for index in range(completed, len(selected)):
            base = selected[index] + 1
            timestamp = month_times[base]
            print(
                f"BEGIN {month} initialization {index + 1}/{len(selected)} {timestamp}",
                flush=True,
            )
            input_times = [timestamp]
            inputs = list(prefetch_pool.map(reader.get, input_times))
            state = torch.from_numpy(np.concatenate(inputs, axis=0)[None]).to(device)
            persistence = state[:, -71:].clone()
            del inputs
            pending_targets = {
                lead: prefetch_pool.submit(reader.get, month_times[base + lead])
                for lead in LEADS[:2]
            }
            with torch.inference_mode():
                for step in range(1, max(LEADS) + 1):
                    tick = time.monotonic()
                    prediction = model(state)
                    state = prediction
                    if step in LEADS:
                        target_values = pending_targets.pop(step).result()
                        target = torch.from_numpy(target_values[None]).to(device)
                        del target_values
                        next_leads = [
                            lead
                            for lead in LEADS
                            if lead > step and lead not in pending_targets
                        ]
                        if next_leads:
                            next_lead = next_leads[0]
                            pending_targets[next_lead] = prefetch_pool.submit(
                                reader.get, month_times[base + next_lead]
                            )
                        for method, candidate in [
                            ("model", prediction),
                            ("persistence", persistence),
                            ("training_climatology", climate),
                        ]:
                            accumulators[method][step].update(
                                candidate, target, channel_stds, latitudes, climate
                            )
                        objective_sums[step] += float(
                            objective(prediction, target).item()
                        )
                        del target
                    if device.type == "mps":
                        torch.mps.synchronize()
                    print(
                        f"{month} sample {index + 1}/{len(selected)} lead {step * 6}h done ({time.monotonic() - tick:.1f}s)",
                        flush=True,
                    )
            values = {"completed": np.asarray(index + 1)}
            for method in METHODS:
                for lead in LEADS:
                    totals = accumulators[method][lead]._totals
                    if totals is None:
                        raise ValueError("Cannot save empty metric reductions")
                    values[f"{method}_{lead}"] = totals.cpu().numpy()
            values.update(
                {
                    f"objective_{lead}": np.asarray(objective_sums[lead])
                    for lead in LEADS
                }
            )
            temporary = directory / "reductions.tmp.npz"
            np.savez(temporary, **values)
            os.replace(temporary, reduction_path)
            write_tables(
                directory, accumulators, channel_names(), units, objective_sums
            )
            atomic_json(
                status_path,
                dict(
                    month=month,
                    completed=index + 1,
                    total=len(selected),
                    complete=index + 1 == len(selected),
                    available_initializations=len(month_times) - 29,
                    selected_indices=selected,
                    initialization_times=initializations,
                    elapsed_this_process_seconds=time.monotonic() - begin,
                    device=str(device),
                    torch=torch.__version__,
                    runtime_mismatches=list(differences),
                    raw_data_saved=False,
                ),
            )
            del state, persistence, prediction
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()
            if device.type == "mps":
                print(
                    f"MPS memory after commit: live {torch.mps.current_allocated_memory() / 1048576:.1f} MiB, driver {torch.mps.driver_allocated_memory() / 1048576:.1f} MiB",
                    flush=True,
                )
            print(f"COMMITTED {month} {index + 1}/{len(selected)}", flush=True)
        if args.one_month:
            break
    prefetch_pool.shutdown()
    reader.pool.shutdown()
    source.close()
    for _, _, local, _ in reader.local_sources:
        local.close()
    if not all(
        (
            (output / month / "progress.json").exists()
            and json.loads((output / month / "progress.json").read_text()).get(
                "complete"
            )
            for month in months
        )
    ):
        print(
            "MONTH COMPLETE; remaining months will resume in the next process",
            flush=True,
        )
        return
    atomic_json(
        output / "completion.json",
        dict(complete=True, months=months, samples_per_month=args.samples),
    )
    monthly.combine_results(output)
    print("ALL SEASONAL EVALUATIONS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
