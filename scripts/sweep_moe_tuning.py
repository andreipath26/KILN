#!/usr/bin/env python3
"""Run a reproducible KILN MoE cache/thread/context tuning matrix.

Each configuration runs in a fresh KILN process. Raw JSON and stderr are kept
per configuration so failed or memory-constrained settings remain inspectable.
This utility measures exact greedy inference only; it does not introduce
approximate routing or claim model-quality parity with an FP16 reference.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def parse_proc_cpuinfo(text: str) -> dict[str, Any]:
    """Extract stable CPU identity and relevant ISA flags from Linux procfs."""
    first: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            if first:
                break
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        first[key.strip().lower()] = value.strip()
    model = first.get("model name") or first.get("hardware") or first.get("processor")
    raw_flags = first.get("flags") or first.get("features") or ""
    relevant = {
        "avx2", "avx_vnni", "avx_vnni_int8", "avx_vnni_int16",
        "avx512f", "avx512_vnni", "fma", "f16c", "neon", "asimd",
        "sve", "asimddp", "dotprod",
    }
    flags = sorted(flag for flag in raw_flags.split() if flag.lower() in relevant)
    return {"model": model, "reported_isa_flags": flags}


def parse_proc_meminfo(text: str) -> dict[str, int]:
    """Return host memory totals from Linux procfs in bytes."""
    values: dict[str, int] = {}
    for line in text.splitlines():
        key, separator, remainder = line.partition(":")
        if not separator:
            continue
        parts = remainder.split()
        if len(parts) >= 2 and parts[1] == "kB":
            try:
                values[key] = int(parts[0]) * 1024
            except ValueError:
                continue
    return {
        name: values[key]
        for name, key in (("total_bytes", "MemTotal"), ("available_bytes", "MemAvailable"))
        if key in values
    }


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None


def linux_memory_provenance() -> dict[str, int | None]:
    """Capture host availability and current cgroup memory pressure at sweep start."""
    result: dict[str, int | None] = {
        "host_total_bytes": None,
        "host_available_bytes": None,
        "cgroup_limit_bytes": None,
        "cgroup_usage_bytes": None,
        "effective_headroom_bytes": None,
    }
    meminfo = _read_text(Path("/proc/meminfo"))
    if meminfo:
        parsed = parse_proc_meminfo(meminfo)
        result["host_total_bytes"] = parsed.get("total_bytes")
        result["host_available_bytes"] = parsed.get("available_bytes")

    groups = _read_text(Path("/proc/self/cgroup"))
    if groups:
        for line in groups.splitlines():
            fields = line.split(":", 2)
            if len(fields) != 3:
                continue
            _, controllers, membership = fields
            if controllers == "":
                mount, limit_name, usage_name = Path("/sys/fs/cgroup"), "memory.max", "memory.current"
            elif "memory" in controllers.split(","):
                mount = Path("/sys/fs/cgroup/memory")
                limit_name, usage_name = "memory.limit_in_bytes", "memory.usage_in_bytes"
            else:
                continue

            relative_parts = [part for part in Path(membership).parts if part not in ("/", "")]
            if any(part in (".", "..") for part in relative_parts):
                continue
            current = mount.joinpath(*relative_parts)
            dirs: list[Path] = []
            while current == mount or mount in current.parents:
                dirs.append(current)
                if current == mount:
                    break
                current = current.parent

            limits: list[int] = []
            usages: list[int] = []
            for directory in dirs:
                raw_limit = _read_text(directory / limit_name)
                if raw_limit and raw_limit.isdigit():
                    limit = int(raw_limit)
                    if 0 < limit < (1 << 60):
                        limits.append(limit)
                        raw_usage = _read_text(directory / usage_name)
                        if raw_usage and raw_usage.isdigit():
                            usages.append(int(raw_usage))
            if limits:
                result["cgroup_limit_bytes"] = min(limits)
                # Provenance only: leave headroom unknown if any visible limit's
                # usage was unreadable; never invent a free-memory value.
                headrooms = []
                for directory in dirs:
                    raw_limit = _read_text(directory / limit_name)
                    if not raw_limit or not raw_limit.isdigit():
                        continue
                    limit = int(raw_limit)
                    if limit <= 0 or limit >= (1 << 60):
                        continue
                    raw_usage = _read_text(directory / usage_name)
                    headrooms.append(max(0, limit - int(raw_usage)) if raw_usage and raw_usage.isdigit() else 0)
                result["cgroup_usage_bytes"] = usages[0] if usages else None
                if headrooms:
                    cgroup_headroom = min(headrooms)
                    host_available = result["host_available_bytes"]
                    result["effective_headroom_bytes"] = (
                        min(host_available, cgroup_headroom)
                        if host_available is not None else cgroup_headroom
                    )
            break
    if result["effective_headroom_bytes"] is None:
        result["effective_headroom_bytes"] = result["host_available_bytes"]
    return result


def host_metadata() -> dict[str, Any]:
    """Capture reproducibility context without making optional probes fatal."""
    host: dict[str, Any] = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
    }
    if platform.system() == "Linux":
        cpuinfo = _read_text(Path("/proc/cpuinfo"))
        host["cpu"] = parse_proc_cpuinfo(cpuinfo) if cpuinfo else {}
        host["memory"] = linux_memory_provenance()
        governor = _read_text(Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"))
        frequency = _read_text(Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"))
        if governor:
            host["cpu_governor"] = governor
        if frequency and frequency.isdigit():
            host["cpu0_frequency_khz_at_start"] = int(frequency)
        temperatures: dict[str, float] = {}
        for path in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp")):
            raw = _read_text(path)
            if raw and raw.lstrip("-").isdigit():
                temperatures[path.parent.name] = int(raw) / 1000.0
        if temperatures:
            host["thermal_zones_celsius_at_start"] = temperatures
    return host


def parse_int_list(raw: str, *, name: str, allow_zero: bool = False) -> list[int]:
    values: list[int] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            raise argparse.ArgumentTypeError(f"{name} contains an empty value")
        try:
            value = int(item)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"{name} values must be integers: {item!r}") from exc
        if value < 0 or (value == 0 and not allow_zero):
            floor = "0" if allow_zero else "1"
            raise argparse.ArgumentTypeError(f"{name} values must be >= {floor}")
        if value in values:
            raise argparse.ArgumentTypeError(f"{name} values must be unique: {value}")
        values.append(value)
    if not values:
        raise argparse.ArgumentTypeError(f"{name} requires at least one value")
    return values


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configurations(threads: list[int], caches: list[int], contexts: list[int]) -> list[dict[str, int]]:
    return [
        {"threads": thread_count, "cache_mib": cache_mib, "context": context}
        for thread_count, cache_mib, context in itertools.product(threads, caches, contexts)
    ]


def command_for(
    binary: Path, model: Path, config: dict[str, int], *, prompt: str,
    tokens: int, runs: int, warmup: int, batch: int, ubatch: int,
) -> list[str]:
    return [
        str(binary), "bench", str(model), "--prompt", prompt,
        "--tokens", str(tokens), "--runs", str(runs), "--warmup", str(warmup),
        "--threads", str(config["threads"]), "--ctx", str(config["context"]),
        "--batch", str(batch), "--ubatch", str(ubatch),
        "--lazy-moe-experts", "--expert-cache-mb", str(config["cache_mib"]),
        "--native-greedy", "--json",
    ]


def run_digests(payload: dict[str, Any]) -> list[str] | None:
    runs = payload.get("runs")
    if not isinstance(runs, list) or not runs:
        return None
    # KILN's bench JSON names the digest by its encoding. Accept the concise
    # alias too so saved reports from earlier prototypes remain readable.
    digests = [
        (run.get("token_ids_sha256_le_i32") or run.get("token_ids_sha256"))
        if isinstance(run, dict) else None
        for run in runs
    ]
    for digest in digests:
        if not isinstance(digest, str) or len(digest) != 64:
            return None
        try:
            int(digest, 16)
        except ValueError:
            return None
    return digests


def metric(payload: dict[str, Any], group: str, stat: str = "median") -> float | None:
    statistics = payload.get("statistics")
    if not isinstance(statistics, dict):
        return None
    group_values = statistics.get(group)
    if not isinstance(group_values, dict):
        return None
    value = group_values.get(stat)
    return value if isinstance(value, (int, float)) else None


def cache_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        name: payload.get(name)
        for name in ("expert_cache_hits", "expert_cache_misses", "bytes_read_async", "stall_ms")
    }


def result_row(config: dict[str, int], payload: dict[str, Any], baseline: list[str] | None) -> dict[str, Any]:
    digests = run_digests(payload)
    parity = "inconclusive" if digests is None or baseline is None else (
        "pass" if digests == baseline else "fail"
    )
    memory = payload.get("process_memory", {})
    after = memory.get("after_benchmark", {}) if isinstance(memory, dict) else {}
    return {
        **config,
        "status": "completed",
        "decode_tokens_per_second_median": metric(payload, "decode_tokens_per_second"),
        "decode_tokens_per_second_mean": metric(payload, "decode_tokens_per_second", "mean"),
        "storage_read_mib_per_token_median": metric(
            payload, "process_storage_read_mib_per_generated_token"
        ),
        "rss_after_benchmark_kib": after.get("rss") if isinstance(after, dict) else None,
        "token_parity_vs_first_configuration": parity,
        "token_ids_sha256_by_run": digests,
        **cache_metrics(payload),
    }


def write_summary(out: Path, summary: dict[str, Any]) -> None:
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    columns = [
        "threads", "cache_mib", "context", "status", "decode_tokens_per_second_median",
        "decode_tokens_per_second_mean", "storage_read_mib_per_token_median",
        "rss_after_benchmark_kib", "token_parity_vs_first_configuration",
        "expert_cache_hits", "expert_cache_misses", "bytes_read_async", "stall_ms", "error",
    ]
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary["results"])


def execute(args: argparse.Namespace) -> int:
    model = args.model.expanduser().resolve()
    binary = args.kiln_bin.expanduser().resolve()
    out = args.out.expanduser().resolve()
    if not model.is_file() or not os.access(model, os.R_OK):
        raise ValueError(f"readable model file required: {model}")
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError(f"executable KILN binary required: {binary}")
    if out.exists():
        raise ValueError(f"output path already exists; choose a new directory: {out}")
    if args.tokens < 1 or args.runs < 1 or args.batch < 1 or args.warmup < 0:
        raise ValueError("tokens, runs, and batch must be positive; warmup cannot be negative")
    if args.ubatch < 1 or args.ubatch > args.batch:
        raise ValueError("ubatch must be in 1..=batch")
    prompt = args.prompt
    prompt_file_sha256 = None
    if args.prompt_file is not None:
        prompt_file = args.prompt_file.expanduser().resolve()
        if not prompt_file.is_file() or not os.access(prompt_file, os.R_OK):
            raise ValueError(f"readable prompt file required: {prompt_file}")
        prompt_bytes = prompt_file.read_bytes()
        try:
            prompt = prompt_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"prompt file must be UTF-8: {prompt_file}") from exc
        if not prompt.strip():
            raise ValueError(f"prompt file must not be empty: {prompt_file}")
        prompt_file_sha256 = hashlib.sha256(prompt_bytes).hexdigest()

    matrix = configurations(args.threads, args.cache_mib, args.contexts)
    out.mkdir(parents=True, mode=0o700)
    summary: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "model": str(model),
        "model_size_bytes": model.stat().st_size,
        "model_sha256": sha256_file(model),
        "kiln_binary": str(binary),
        "kiln_binary_sha256": sha256_file(binary),
        "host": host_metadata(),
        "prompt": prompt,
        "prompt_file_sha256": prompt_file_sha256,
        "tokens": args.tokens,
        "runs": args.runs,
        "warmup": args.warmup,
        "batch": args.batch,
        "ubatch": args.ubatch,
        "cache_semantics": "expert cache capacity in MiB; 0 is an intentional no-cache control",
        "quality_boundary": "exact greedy token hashes are compared; this is not an FP16 quality evaluation",
        "results": [],
    }
    (out / "provenance.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    baseline: list[str] | None = None
    failed = False
    for index, config in enumerate(matrix, start=1):
        argv = command_for(binary, model, config, prompt=prompt, tokens=args.tokens,
                           runs=args.runs, warmup=args.warmup, batch=args.batch, ubatch=args.ubatch)
        prefix = f"config-{index:03d}"
        completed = subprocess.run(argv, cwd=ROOT, text=True, capture_output=True, check=False)
        (out / f"{prefix}.stdout.log").write_text(completed.stdout, encoding="utf-8")
        (out / f"{prefix}.stderr.log").write_text(completed.stderr, encoding="utf-8")
        if completed.returncode != 0:
            summary["results"].append({**config, "status": "failed", "error":
                                       f"kiln bench exited {completed.returncode}; see {prefix}.stderr.log"})
            failed = True
            break
        try:
            payload = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            summary["results"].append({**config, "status": "failed", "error":
                                       f"invalid JSON from kiln bench: {exc}; see {prefix}.stdout.log"})
            failed = True
            break
        (out / f"{prefix}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        row = result_row(config, payload, baseline)
        if baseline is None and row["token_ids_sha256_by_run"] is not None:
            baseline = row["token_ids_sha256_by_run"]
            row["token_parity_vs_first_configuration"] = "baseline"
        summary["results"].append(row)
        if row["token_parity_vs_first_configuration"] == "fail":
            failed = True

    if len(summary["results"]) < len(matrix):
        for config in matrix[len(summary["results"]):]:
            summary["results"].append({**config, "status": "not_run_after_failure"})
    parity_values = [row.get("token_parity_vs_first_configuration") for row in summary["results"]
                     if row.get("status") == "completed"]
    inconclusive = any(value == "inconclusive" for value in parity_values)
    summary["status"] = "fail" if failed else "inconclusive" if inconclusive else "pass"
    summary["configuration_count"] = len(matrix)
    write_summary(out, summary)
    print(f"MoE tuning sweep {summary['status']}: {out}")
    return 1 if failed else 2 if inconclusive else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kiln-bin", type=Path, default=ROOT / "target/release/kiln")
    parser.add_argument("--threads", type=lambda raw: parse_int_list(raw, name="threads"), default=[2, 4])
    parser.add_argument("--cache-mib", type=lambda raw: parse_int_list(raw, name="cache-mib", allow_zero=True),
                        default=[512, 2048])
    parser.add_argument("--contexts", type=lambda raw: parse_int_list(raw, name="contexts"), default=[4096])
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--ubatch", type=int, default=64)
    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument("--prompt", default="The meaning of life is")
    prompt_group.add_argument("--prompt-file", type=Path,
                              help="UTF-8 prompt file; use a fixed long prompt to test actual context depth")
    args = parser.parse_args(argv)
    try:
        return execute(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
