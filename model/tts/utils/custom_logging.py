import collections
import logging as base_logging
import socket
import time
from typing import Any

import lightning.fabric as lightning_fabric
from absl import logging
from absl.logging import converter

from model.tts.core import constants


class _HostnameLogFormatter(logging.PythonFormatter):
    """Custom formatter that includes the hostname and local rank."""

    def __init__(self, global_rank: int, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._hostname = socket.gethostname()
        self._global_rank = global_rank

    def _is_non_absl_fatal_record(self, log_record: Any) -> bool:
        return log_record.levelno >= base_logging.FATAL and not log_record.__dict__.get(
            logging._ABSL_LOG_FATAL, False
        )

    def format(self, record: Any) -> Any:
        created_tuple = time.localtime(record.created)
        created_microsecond = int(record.created % 1.0 * 1e6)

        critical_prefix = ""
        level = record.levelno
        if self._is_non_absl_fatal_record(record):
            # When the level is FATAL, but not logged from absl, lower the level so
            # it's treated as ERROR.
            level = base_logging.ERROR
            critical_prefix = logging._CRITICAL_PREFIX
        severity = converter.get_initial_for_level(level)

        prefix = "%c%02d%02d %02d:%02d:%02d.%06d %s/%d %s:%d] %s" % (  # noqa: UP031
            severity,
            created_tuple.tm_mon,
            created_tuple.tm_mday,
            created_tuple.tm_hour,
            created_tuple.tm_min,
            created_tuple.tm_sec,
            created_microsecond,
            self._hostname,
            self._global_rank,
            record.filename,
            record.lineno,
            critical_prefix,
        )  # noqa: UP031

        return prefix + super(logging.PythonFormatter, self).format(record)


class Statistics:
    """Running training metrics for the aggregated (total) split only."""

    def __init__(self, sources: list[str] | None = None):
        del sources  # Dataset names are ignored; only total metrics are tracked.
        self.step = 0
        self.stats_to_sum = collections.defaultdict(float)
        self.curr_source_counter = {constants.TOTAL_SOURCE: 0}
        self.curr_metrics = {constants.TOTAL_SOURCE: collections.defaultdict(float)}
        self.sources = [constants.TOTAL_SOURCE]

    def record(
        self,
        metrics: dict[str, float],
        sources: list[str] | None = None,
        stats_to_sum: dict[str, float] | None = None,
    ):
        del sources  # Per-dataset sources are not logged.
        if stats_to_sum is None:
            stats_to_sum = {}

        total = constants.TOTAL_SOURCE
        self.curr_source_counter[total] += 1
        for key, value in metrics.items():
            self.curr_metrics[total][key] += value
        for key, value in stats_to_sum.items():
            if key == constants.TOTAL_SOURCE:
                continue
            self.stats_to_sum[key] += value

    def start_micro_batch_training(self):
        self.curr_metrics[constants.TOTAL_SOURCE] = collections.defaultdict(float)
        self.curr_source_counter[constants.TOTAL_SOURCE] = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "stats_to_sum": dict(self.stats_to_sum),
            "curr_source_counter": {constants.TOTAL_SOURCE: self.curr_source_counter[constants.TOTAL_SOURCE]},
            "curr_metrics": {
                constants.TOTAL_SOURCE: dict(self.curr_metrics[constants.TOTAL_SOURCE])
            },
            "sources": [constants.TOTAL_SOURCE],
        }

    @staticmethod
    def from_dict(metric_stats_dict: dict[str, Any]) -> "Statistics":
        stats = Statistics()
        stats.step = metric_stats_dict["step"]
        raw_stats_to_sum = dict(metric_stats_dict.get("stats_to_sum", {}))
        # Drop leftover per-dataset sample counters from older checkpoints.
        loaded_sources = set(metric_stats_dict.get("sources", []))
        stats.stats_to_sum = collections.defaultdict(
            float,
            {
                key: value
                for key, value in raw_stats_to_sum.items()
                if key not in loaded_sources
            },
        )

        total = constants.TOTAL_SOURCE
        curr_metrics = metric_stats_dict.get("curr_metrics", {})
        total_metrics = curr_metrics.get(total, {})
        stats.curr_metrics = {total: collections.defaultdict(float, total_metrics)}
        curr_counter = metric_stats_dict.get("curr_source_counter", {})
        stats.curr_source_counter = {total: int(curr_counter.get(total, 0))}
        return stats


class Timer:
    """Timer class for measuring time."""

    def __enter__(self):
        self.time = time.perf_counter()
        return self

    def __exit__(self, *args, **kwargs):
        self.time = time.perf_counter() - self.time

    def get_duration(self) -> float:
        """Returns time elapsed in seconds."""
        return self.time


def reconfigure_absl_logging_handler(global_rank: int = 0):
    """Reconfigures the absl logging handler to use the custom formatter."""
    logger = base_logging.getLogger()
    absl_handler = None
    for handler in logger.handlers:
        if isinstance(handler, logging.ABSLHandler):
            absl_handler = handler
            break

    if absl_handler:
        # Set the formatter to the custom formatter
        absl_handler.setFormatter(_HostnameLogFormatter(global_rank))
    else:
        raise ValueError("No absl handler found in logger handlers.")


def rewrite_logs_for_wandb(logs: dict[str, float]) -> dict[str, float]:
    """Rewrites the logs to be compatible with the pipeline logger."""

    # Replace train_ with train/ and eval_ with eval/.
    new_d = {}
    for key, value in logs.items():
        if key.startswith("train_"):
            new_key = key.replace("train_", "train/")
        elif key.startswith("eval_"):
            new_key = key.replace("eval_", "eval/")
        else:
            new_key = key
        new_d[new_key] = value

    return new_d


def get_logging_stats(
    fabric: lightning_fabric.Fabric,
    statistics: Statistics,
    *,
    steps_per_epoch: int,
    total_samples_per_step: int,
    learning_rate: float,
    running_data_reading_time: float,
    running_step_time: float,
) -> dict[str, Any]:
    """Returns a dictionary with the statistics to be logged for the training set.

    It's assumed each rank calls this function having ensured all ranks have same keys
    for each dictionary used.
    """

    def _compute_avg(
        metric: float, counter: dict[str, float], source: str
    ) -> float | None:
        numerator = fabric.all_reduce(metric, reduce_op="sum").item()
        denominator = fabric.all_reduce(counter.get(source, 0), reduce_op="sum").item()
        if denominator == 0:
            return None
        return numerator / denominator

    if steps_per_epoch == 0:
        raise ValueError("steps_per_epoch cannot be 0.")
    if running_step_time == 0.0:
        raise ValueError("running_step_time cannot be 0.0")

    result = {
        "epoch": statistics.step / steps_per_epoch,
        "learning_rate": learning_rate,
        "step_time": running_step_time,
        "data_reading_time": running_data_reading_time,
        "total_samples_per_sec": total_samples_per_step / running_step_time,
    }

    for key, value in statistics.stats_to_sum.items():
        result[key] = fabric.all_reduce(value, reduce_op="sum").item()

    total = constants.TOTAL_SOURCE
    for key, value in statistics.curr_metrics[total].items():
        averaged = _compute_avg(value, statistics.curr_source_counter, total)
        if averaged is not None:
            result[key] = averaged

    # Keep more precision for learning rate and limit all other numeric values.
    for key, value in result.items():
        if key == "learning_rate" and isinstance(value, float):
            result[key] = round(value, 8)
            continue
        if isinstance(value, float):
            result[key] = round(value, 4)

    # Mark that all computed metrics are for the training set.
    return {f"train_{k}": v for k, v in result.items()}
