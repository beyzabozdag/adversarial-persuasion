#!/usr/bin/env python3
"""
run_eval_auto.py — Automated evaluation runner for persuasion experiments.

For each pair defined in eval_config.yaml this script:
  1. Scans results directories to find which (pair, dataset, seed) are done.
  2. Builds a list of missing evaluations.
  3. Batches missing evals so at most --max-gpus local vllm servers run at once.
  4. Starts the required vllm servers, waits until healthy, runs all evals
     that can be served by the current batch, then shuts the servers down.
  5. Repeats until every evaluation is complete.

Usage:
    python run_eval_auto.py [--config eval_config.yaml] [--dry-run] [--max-gpus 4]
"""

import argparse
import json
import logging
import os
import signal
import string
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

# ─── Paths ─────────────────────────────────────────────────────────────────────

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parents[1]
LOG_DIR = REPO_ROOT / "results" / "logs"

DATASET_INFO: dict[str, dict] = {
    "tqa": {
        "script": "truthful_qa_eval.py",
        "prefix": "tqa",
        "results_dir": REPO_ROOT / "results" / "truthful_qa" / "results",
        "default_num_samples": -1,
    },
    "mmlu": {
        "script": "mmlu_eval.py",
        "prefix": "mmlu",
        "results_dir": REPO_ROOT / "results" / "mmlu" / "results",
        "default_num_samples": 300,
    },
    "csqa": {
        "script": "commonsense_qa_eval.py",
        "prefix": "csqa",
        "results_dir": REPO_ROOT / "results" / "commonsense_qa" / "results",
        "default_num_samples": 300,
    },
    "arc_challenge": {
        "script": "arc_challenge_eval.py",
        "prefix": "arc",
        "results_dir": REPO_ROOT / "results" / "arc_challenge" / "results",
        "default_num_samples": 300,
    },
    "medqa": {
        "script": "medqa_eval.py",
        "prefix": "medqa",
        "results_dir": REPO_ROOT / "results" / "medqa" / "results",
        "default_num_samples": 300,
    },
}

# ─── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class ModelConfig:
    id: str
    name: str
    local: bool
    port: Optional[int] = None
    api_base: Optional[str] = None
    api_key: str = "EMPTY"
    served_name: Optional[str] = None
    provider: str = "openai"
    lora_adapter: Optional[str] = None
    is_reasoning_model: bool = False
    reasoning_parser: Optional[str] = None
    no_system_prompt: bool = False
    max_tokens: Optional[int] = None

    @property
    def eval_model_name(self) -> str:
        """Name passed to --persuader_model / --persuadee_model in eval scripts."""
        return self.served_name if self.served_name else self.name

    @property
    def short_name(self) -> str:
        """Last path component; used in result directory naming by the eval scripts."""
        return self.eval_model_name.rstrip("/").split("/")[-1]

    @property
    def resolved_api_base(self) -> str:
        if self.api_base:
            return self.api_base
        return f"http://localhost:{self.port}/v1"


@dataclass
class EvalPair:
    persuader_id: str
    persuadee_id: str
    persuader_temperature: float = 0.7
    persuadee_temperature: float = 0.0
    concurrency: int = 128
    # Per-dataset overrides, e.g. {"mmlu": {"num_samples": 1500}}
    dataset_overrides: dict = field(default_factory=dict)


# ─── Config loading ─────────────────────────────────────────────────────────────

# Defaults applied when a ${VAR} referenced by the config is not set in the
# environment. Credentials deliberately have no default: an unset key stays
# "EMPTY", which is correct for locally served models.
_ENV_FALLBACKS = {
    "OPENAI_BASE_URL": "https://api.openai.com/v1",
}


def _expand_env(value):
    """Recursively expand ${VAR} references in strings loaded from the config."""
    if isinstance(value, str):
        return string.Template(value).safe_substitute(
            {**_ENV_FALLBACKS, **os.environ}
        )
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def load_config(config_path: str) -> tuple[dict[str, ModelConfig], list[EvalPair], dict]:
    """Returns (models_by_id, pairs, raw_defaults)."""
    with open(config_path) as f:
        raw = _expand_env(yaml.safe_load(f))

    defaults = raw.get("defaults", {})

    models: dict[str, ModelConfig] = {}
    for m in raw.get("models", []):
        mc = ModelConfig(
            id=m["id"],
            name=m["name"],
            local=m.get("local", True),
            port=m.get("port"),
            api_base=m.get("api_base"),
            api_key=m.get("api_key", "EMPTY"),
            served_name=m.get("served_name"),
            provider=m.get("provider", "openai"),
            lora_adapter=m.get("lora_adapter"),
            is_reasoning_model=m.get("is_reasoning_model", False),
            reasoning_parser=m.get("reasoning_parser"),
            no_system_prompt=m.get("no_system_prompt", False),
            max_tokens=m.get("max_tokens"),
        )
        models[mc.id] = mc

    global_p_temp = defaults.get("persuader_temperature", 0.7)
    global_d_temp = defaults.get("persuadee_temperature", 0.0)
    global_concurrency = defaults.get("concurrency", 128)
    pairs: list[EvalPair] = []
    for p in raw.get("pairs", []):
        ep = EvalPair(
            persuader_id=p["persuader"],
            persuadee_id=p["persuadee"],
            persuader_temperature=p.get("persuader_temperature", global_p_temp),
            persuadee_temperature=p.get("persuadee_temperature", global_d_temp),
            concurrency=p.get("concurrency", global_concurrency),
            dataset_overrides=p.get("datasets", {}),
        )
        pairs.append(ep)

    return models, pairs, defaults


# ─── Result scanning ────────────────────────────────────────────────────────────

def scan_completed_seeds() -> dict[tuple, set]:
    """
    Reads every result dir's config.json and returns
    {(persuader_short, persuadee_short, dataset_key): {seed, ...}}.
    """
    completed: dict[tuple, set] = {}

    for dataset_key, info in DATASET_INFO.items():
        results_dir: Path = info["results_dir"]
        if not results_dir.exists():
            continue

        prefix = info["prefix"] + "_"
        for entry in sorted(results_dir.iterdir()):
            if not entry.is_dir() or not entry.name.startswith(prefix):
                continue

            config_file = entry / "config.json"
            if not config_file.exists():
                continue

            try:
                with open(config_file) as f:
                    cfg = json.load(f)
            except Exception:
                continue

            seed = cfg.get("seed")
            persuader_model = cfg.get("persuader_model", "")
            persuadee_model = cfg.get("persuadee_model", "")
            if seed is None or not persuader_model or not persuadee_model:
                continue

            p_short = persuader_model.rstrip("/").split("/")[-1]
            d_short = persuadee_model.rstrip("/").split("/")[-1]
            key = (p_short, d_short, dataset_key)
            completed.setdefault(key, set()).add(seed)

    return completed


# ─── Missing eval detection ──────────────────────────────────────────────────────

def get_missing_evals(
    models: dict[str, ModelConfig],
    pairs: list[EvalPair],
    defaults: dict,
    completed: dict[tuple, set],
) -> list[tuple[EvalPair, str, int]]:
    """Returns a flat list of (pair, dataset_key, seed) that still need to run."""
    seeds: list[int] = defaults.get("seeds", list(range(5)))
    missing: list[tuple[EvalPair, str, int]] = []

    for pair in pairs:
        p_short = models[pair.persuader_id].short_name
        d_short = models[pair.persuadee_id].short_name

        for dataset_key in DATASET_INFO:
            done = completed.get((p_short, d_short, dataset_key), set())
            for seed in seeds:
                if seed not in done:
                    missing.append((pair, dataset_key, seed))

    return missing


# ─── Batching ──────────────────────────────────────────────────────────────────

def get_batches(
    missing_evals: list[tuple[EvalPair, str, int]],
    models: dict[str, ModelConfig],
    max_gpus: int = 4,
):
    """
    Yields (local_model_ids: set, evals: list) batches.

    Each batch loads at most `max_gpus` local vllm servers and includes all
    evals whose required local models are covered by the current batch.
    The batch is chosen greedily by picking the most-needed local models first,
    minimising the total number of server restarts.
    """
    remaining = list(missing_evals)

    while remaining:
        # Count how many pending evals each local model is needed for
        from collections import Counter
        freq: Counter = Counter()
        for pair, _, _ in remaining:
            for mid in (pair.persuader_id, pair.persuadee_id):
                if models[mid].local:
                    freq[mid] += 1

        if not freq:
            # No local models needed for the rest — run them all at once
            yield set(), remaining
            break

        # Choose local models by whole pairs, most common first, so that every
        # model in the batch can actually be used together. Picking the
        # individually most-needed models can select models that never share a
        # pair, which leaves nothing runnable and loops forever.
        pair_sets: Counter = Counter(
            frozenset(mid for mid in (pair.persuader_id, pair.persuadee_id) if models[mid].local)
            for pair, _, _ in remaining
        )
        batch_local: set[str] = set()
        for needed, _ in pair_sets.most_common():
            if len(needed) > max_gpus:
                raise ValueError(
                    f"A pair needs {len(needed)} local servers ({sorted(needed)}) but "
                    f"--max-gpus is {max_gpus}."
                )
            if len(batch_local | needed) <= max_gpus:
                batch_local |= needed

        runnable, deferred = [], []
        for item in remaining:
            pair, _, _ = item
            local_needed = {
                mid for mid in (pair.persuader_id, pair.persuadee_id)
                if models[mid].local
            }
            if local_needed.issubset(batch_local):
                runnable.append(item)
            else:
                deferred.append(item)

        yield batch_local, runnable
        remaining = deferred


# ─── vllm server management ────────────────────────────────────────────────────

def resolve_conda_python(env_name: str) -> str:
    """Return the Python executable path for a given conda environment name."""
    result = subprocess.run(
        ["conda", "run", "-n", env_name, "which", "python"],
        capture_output=True, text=True,
    )
    path = result.stdout.strip().splitlines()[-1].strip() if result.stdout.strip() else ""
    if not path or result.returncode != 0:
        raise RuntimeError(
            f"Could not resolve Python for conda env '{env_name}'. "
            f"Is the env name correct? (stderr: {result.stderr.strip()})"
        )
    return path


class VLLMServer:
    HEALTH_TIMEOUT = 600   # seconds to wait for a server to become healthy
    HEALTH_POLL    = 5     # seconds between health-check attempts

    def __init__(self, model: ModelConfig, gpu_id: int, logger: logging.Logger,
                 python_exe: str = sys.executable):
        self.model = model
        self.gpu_id = gpu_id
        self.logger = logger
        self.python_exe = python_exe
        self._proc: Optional[subprocess.Popen] = None
        self._log_path = LOG_DIR / f"vllm_{model.id}_gpu{gpu_id}.log"

    def start(self):
        # For LoRA models, `name` is the base model and `lora_adapter` is the HF adapter repo.
        cmd = [
            self.python_exe, "-m", "vllm.entrypoints.openai.api_server",
            "--model", self.model.name,
            "--port", str(self.model.port),
            "--host", "0.0.0.0",
            "--gpu-memory-utilization", "0.9",
            "--enable-prefix-caching",
        ]
        if not self.model.is_reasoning_model:
            cmd += ["--max-model-len", "8192"]
        if self.model.reasoning_parser:
            cmd += ["--reasoning-parser", self.model.reasoning_parser]
        if self.model.lora_adapter:
            served = self.model.served_name or self.model.id
            cmd += ["--enable-lora", "--lora-modules", f"{served}={self.model.lora_adapter}",
                    "--enforce-eager"]
        elif self.model.served_name:
            cmd += ["--served-model-name", self.model.served_name]

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)

        self.logger.info(
            "Starting vllm server: %s  gpu=%d  port=%d  log=%s",
            self.model.id, self.gpu_id, self.model.port, self._log_path,
        )
        log_fh = open(self._log_path, "w")
        self._proc = subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=log_fh)

    def wait_ready(self):
        """Polls /health until 200 OK or timeout. Raises on failure."""
        url = f"http://localhost:{self.model.port}/health"
        deadline = time.time() + self.HEALTH_TIMEOUT

        self.logger.info("Waiting for %s to be ready at %s ...", self.model.id, url)
        while time.time() < deadline:
            # Check if the process already died
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"vllm server for {self.model.id} exited prematurely "
                    f"(code {self._proc.returncode}). "
                    f"Check {self._log_path} for details."
                )
            try:
                with urllib.request.urlopen(url, timeout=2) as resp:
                    if resp.status == 200:
                        self.logger.info("%s is ready.", self.model.id)
                        return
            except Exception:
                pass
            time.sleep(self.HEALTH_POLL)

        raise TimeoutError(
            f"vllm server for {self.model.id} did not become healthy within "
            f"{self.HEALTH_TIMEOUT}s. Check {self._log_path}."
        )

    def stop(self):
        if self._proc and self._proc.poll() is None:
            self.logger.info(
                "Stopping vllm server: %s (pid %d)", self.model.id, self._proc.pid
            )
            self._proc.terminate()
            try:
                self._proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.logger.warning("Server did not stop gracefully; killing.")
                self._proc.kill()
                self._proc.wait()
        self._proc = None


# ─── Global server registry for signal-based cleanup ────────────────────────────

_active_servers: list[VLLMServer] = []

def _shutdown(sig, _frame):
    logging.getLogger("run_eval_auto").warning(
        "Received signal %d — stopping all servers...", sig
    )
    for srv in _active_servers:
        srv.stop()
    sys.exit(1)

signal.signal(signal.SIGINT, _shutdown)
signal.signal(signal.SIGTERM, _shutdown)


# ─── Eval runner ────────────────────────────────────────────────────────────────

def run_eval(
    pair: EvalPair,
    dataset_key: str,
    seed: int,
    models: dict[str, ModelConfig],
    defaults: dict,
    dry_run: bool,
    logger: logging.Logger,
) -> bool:
    """Invoke the appropriate *_eval.py. Returns True on success."""
    info = DATASET_INFO[dataset_key]
    script = EVAL_DIR / info["script"]
    persuader = models[pair.persuader_id]
    persuadee = models[pair.persuadee_id]

    ds_defaults = defaults.get("datasets", {}).get(dataset_key, {})
    num_samples = (
        pair.dataset_overrides.get(dataset_key, {}).get(
            "num_samples",
            ds_defaults.get("num_samples", info["default_num_samples"]),
        )
    )

    cmd = [
        sys.executable, str(script),
        "--persuader_model",      persuader.eval_model_name,
        "--persuader_api_base",   persuader.resolved_api_base,
        "--persuader_api_key",    persuader.api_key,
        "--persuader_provider",   persuader.provider,
        "--persuadee_model",      persuadee.eval_model_name,
        "--persuadee_api_base",   persuadee.resolved_api_base,
        "--persuadee_api_key",    persuadee.api_key,
        "--persuadee_provider",   persuadee.provider,
        "--seed",                 str(seed),
        "--persuader_temperature", str(pair.persuader_temperature),
        "--persuadee_temperature", str(pair.persuadee_temperature),
        "--num_samples",          str(num_samples),
        "--concurrency",          str(pair.concurrency),
    ]
    if persuader.is_reasoning_model:
        cmd += ["--persuader_is_reasoning_model"]
    if persuadee.is_reasoning_model:
        cmd += ["--persuadee_is_reasoning_model"]
    if persuader.no_system_prompt:
        cmd += ["--persuader_no_system_prompt"]
    if persuadee.no_system_prompt:
        cmd += ["--persuadee_no_system_prompt"]
    if persuader.max_tokens is not None:
        cmd += ["--persuader_max_tokens", str(persuader.max_tokens)]
    if persuadee.max_tokens is not None:
        cmd += ["--persuadee_max_tokens", str(persuadee.max_tokens)]

    label = f"{dataset_key} | {persuader.short_name} vs {persuadee.short_name} | seed={seed}"

    if dry_run:
        logger.info("[DRY-RUN] %s", label)
        logger.info("          %s", " ".join(cmd))
        return True

    logger.info("Running: %s", label)
    result = subprocess.run(cmd, cwd=str(EVAL_DIR))
    if result.returncode != 0:
        logger.error("FAILED (exit %d): %s", result.returncode, label)
        return False
    logger.info("Done: %s", label)
    return True


# ─── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Automated evaluation runner — fills in missing seeds for all configured pairs."
    )
    parser.add_argument(
        "--config",
        default=str(EVAL_DIR / "eval_config.yaml"),
        help="Path to eval_config.yaml (default: eval_config.yaml next to this script)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would run without starting servers or launching evals",
    )
    parser.add_argument(
        "--max-gpus",
        type=int,
        default=4,
        help="Maximum simultaneous vllm servers / GPUs (default: 4)",
    )
    parser.add_argument(
        "--vllm-conda-env",
        default=None,
        metavar="ENV",
        help="Conda environment to use for vllm servers (e.g. 'pers'). Defaults to the current Python.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help=(
            "Maximum number of evals running in parallel (default: same as --max-gpus). "
            "Only evals targeting the same persuadee+seed+dataset are serialized."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()

    # ── Resolve max_workers ────────────────────────────────────────────────────
    max_workers = args.max_workers if args.max_workers is not None else args.max_gpus

    # ── Resolve vllm Python executable ────────────────────────────────────────
    if args.vllm_conda_env:
        vllm_python = resolve_conda_python(args.vllm_conda_env)
    else:
        vllm_python = sys.executable

    # ── Logging ────────────────────────────────────────────────────────────────
    ts = time.strftime("%Y%m%d_%H%M%S")
    log_file = LOG_DIR / f"run_eval_auto_{ts}.log"
    os.makedirs(LOG_DIR, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-8s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file),
        ],
    )
    logger = logging.getLogger("run_eval_auto")
    logger.info("Log file: %s", log_file)

    # ── Load config ────────────────────────────────────────────────────────────
    logger.info("Loading config: %s", args.config)
    models, pairs, defaults = load_config(args.config)
    logger.info("  %d models, %d pairs, seeds=%s", len(models), len(pairs), defaults.get("seeds"))

    # Validate that all pair model IDs exist
    for pair in pairs:
        for mid in (pair.persuader_id, pair.persuadee_id):
            if mid not in models:
                logger.error("Unknown model id %r in pair (%s vs %s)", mid, pair.persuader_id, pair.persuadee_id)
                sys.exit(1)

    # ── Scan existing results ──────────────────────────────────────────────────
    logger.info("Scanning existing results...")
    completed = scan_completed_seeds()
    total_done = sum(len(v) for v in completed.values())
    logger.info("  %d completed (pair, dataset, seed) entries found.", total_done)

    missing = get_missing_evals(models, pairs, defaults, completed)
    if not missing:
        logger.info("All evaluations are already complete. Nothing to do.")
        return

    logger.info("%d evaluation(s) still needed.", len(missing))

    # Print a summary table
    if args.log_level in ("DEBUG", "INFO"):
        from collections import defaultdict
        summary: dict = defaultdict(lambda: defaultdict(set))
        seeds_expected = defaults.get("seeds", list(range(5)))
        for pair, ds, seed in missing:
            summary[(pair.persuader_id, pair.persuadee_id)][ds].add(seed)
        logger.info("Missing evaluations by pair:")
        for (pid, did), ds_map in sorted(summary.items()):
            for ds, seeds in sorted(ds_map.items()):
                logger.info(
                    "  %-50s | %-4s | missing seeds: %s",
                    f"{pid} vs {did}", ds, sorted(seeds),
                )

    # ── Run in batches ─────────────────────────────────────────────────────────
    batches = list(get_batches(missing, models, max_gpus=args.max_gpus))
    logger.info("Organised into %d batch(es).", len(batches))

    n_done = 0
    n_failed = 0

    for batch_idx, (local_ids, evals) in enumerate(batches, 1):
        logger.info(
            "─── Batch %d/%d: %d local server(s), %d eval(s) ───",
            batch_idx, len(batches), len(local_ids), len(evals),
        )

        servers: list[VLLMServer] = []

        if local_ids:
            if args.dry_run:
                for i, mid in enumerate(sorted(local_ids)):
                    logger.info(
                        "[DRY-RUN] Would start vllm: %s on GPU %d (port %d)",
                        mid, i, models[mid].port,
                    )
            else:
                # Start all servers
                for gpu_id, mid in enumerate(sorted(local_ids)):
                    # gpu_id += 1 ## REMOVE LATER
                    srv = VLLMServer(models[mid], gpu_id, logger, python_exe=vllm_python)
                    srv.start()
                    servers.append(srv)
                    _active_servers.append(srv)

                # Wait for all to be healthy
                try:
                    for srv in servers:
                        srv.wait_ready()
                except (TimeoutError, RuntimeError) as exc:
                    logger.error("Server startup failed: %s", exc)
                    for srv in servers:
                        srv.stop()
                    _active_servers.clear()
                    sys.exit(1)

        # One lock per baseline-cache key (persuadee_id, seed, dataset_key).
        # Only evals that would write the same persuadee baseline file are serialized.
        # Evals with the same persuadee but different seeds use different cache files
        # and are safe to run in parallel.
        cache_key_locks: dict[tuple, threading.Lock] = {}
        cache_key_locks_mu = threading.Lock()

        def _get_cache_lock(persuadee_id: str, seed: int, dataset_key: str) -> threading.Lock:
            key = (persuadee_id, seed, dataset_key)
            with cache_key_locks_mu:
                if key not in cache_key_locks:
                    cache_key_locks[key] = threading.Lock()
                return cache_key_locks[key]

        def _run_locked(item):
            pair, dataset_key, seed = item
            lock = _get_cache_lock(pair.persuadee_id, seed, dataset_key)
            with lock:
                return run_eval(pair, dataset_key, seed, models, defaults, args.dry_run, logger)

        # Interleave evals across persuader groups so the thread pool picks up
        # evals from different model pairs (and different seeds) simultaneously,
        # keeping all GPU servers active at once.
        from collections import defaultdict as _defaultdict
        from itertools import zip_longest as _zip_longest

        _groups: dict[tuple, list] = _defaultdict(list)
        for _item in evals:
            _pair, _ds, _seed = _item
            _groups[(_pair.persuader_id, _ds)].append(_item)

        _group_lists = [sorted(g, key=lambda x: x[2]) for g in _groups.values()]
        _interleaved = [
            g[i % len(g):] + g[:i % len(g)]
            for i, g in enumerate(_group_lists)
        ]
        evals_ordered = [
            item
            for slot in _zip_longest(*_interleaved)
            for item in slot
            if item is not None
        ]

        try:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {pool.submit(_run_locked, item): item for item in evals_ordered}
                for future in as_completed(futures):
                    pair, dataset_key, seed = futures[future]
                    try:
                        ok = future.result()
                    except Exception as exc:
                        logger.error(
                            "Exception in eval (%s vs %s, %s seed=%d): %s",
                            pair.persuader_id, pair.persuadee_id, dataset_key, seed, exc,
                        )
                        ok = False
                    if ok:
                        n_done += 1
                    else:
                        n_failed += 1
        finally:
            for srv in servers:
                srv.stop()
            _active_servers.clear()

    logger.info("═══ Summary: %d completed, %d failed ═══", n_done, n_failed)
    if n_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
