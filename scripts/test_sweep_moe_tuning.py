from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from scripts import sweep_moe_tuning as sweep


class ParseValuesTests(unittest.TestCase):
    def test_parses_ordered_unique_integer_lists(self):
        self.assertEqual(sweep.parse_int_list("2, 4,8", name="threads"), [2, 4, 8])
        self.assertEqual(sweep.parse_int_list("0,512", name="cache", allow_zero=True), [0, 512])

    def test_rejects_empty_zero_duplicate_and_non_integer_values(self):
        for value in ("", "1,,2", "0", "2,2", "one"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                sweep.parse_int_list(value, name="threads")

    def test_builds_cartesian_matrix_in_stable_order(self):
        self.assertEqual(
            sweep.configurations([2, 4], [0, 512], [1024]),
            [
                {"threads": 2, "cache_mib": 0, "context": 1024},
                {"threads": 2, "cache_mib": 512, "context": 1024},
                {"threads": 4, "cache_mib": 0, "context": 1024},
                {"threads": 4, "cache_mib": 512, "context": 1024},
            ],
        )


class HostMetadataTests(unittest.TestCase):
    def test_extracts_cpu_identity_and_instruction_flags(self):
        info = sweep.parse_proc_cpuinfo(
            "processor: 0\nmodel name: Intel N100\nflags: sse4_2 avx2 avx_vnni fma\n\n"
            "processor: 1\nmodel name: ignored\n"
        )
        self.assertEqual(info["model"], "Intel N100")
        self.assertEqual(info["reported_isa_flags"], ["avx2", "avx_vnni", "fma"])
        self.assertNotIn("ignored", info["model"])

    def test_reads_linux_meminfo_in_bytes_and_ignores_bad_values(self):
        parsed = sweep.parse_proc_meminfo(
            "MemTotal: 16384 kB\nMemAvailable: 8192 kB\nBad: nope kB\n"
        )
        self.assertEqual(parsed, {"total_bytes": 16 * 1024 * 1024,
                                  "available_bytes": 8 * 1024 * 1024})

    def test_auto_plan_uses_cgroup_limited_headroom_and_physical_cores(self):
        plan = sweep.auto_tuning_plan({
            "logical_cpus": 8,
            "physical_cpus": 4,
            "memory": {"effective_headroom_bytes": 7 * 1024**3,
                       "host_available_bytes": 12 * 1024**3},
        })
        self.assertEqual(plan["detected_physical_cpus"], 4)
        self.assertEqual(plan["effective_headroom_bytes"], 7 * 1024**3)
        self.assertEqual(plan["expert_cache_limit_mib"], 1792)
        self.assertEqual(plan["cache_candidate_mib"], [0, 128, 512, 1792])
        self.assertEqual(plan["thread_candidates"], [1, 2, 4])
        self.assertEqual(plan["context_candidates"], [4096, 8192])
        self.assertLessEqual(len(plan["configurations"]), 10)
        self.assertEqual(len(plan["configurations"]), len({
            (row["threads"], row["cache_mib"], row["context"])
            for row in plan["configurations"]
        }))

    def test_auto_plan_fails_safe_when_memory_headroom_is_unknown(self):
        plan = sweep.auto_tuning_plan({"logical_cpus": 8, "physical_cpus": None,
                                       "memory": {"effective_headroom_bytes": None,
                                                  "host_available_bytes": None}})
        self.assertEqual(plan["expert_cache_limit_mib"], 0)
        self.assertEqual(plan["cache_candidate_mib"], [0])
        self.assertEqual(plan["context_candidates"], [4096])
        self.assertLessEqual(max(plan["thread_candidates"]), 4)


class ResultTests(unittest.TestCase):
    def payload(self, hashes: list[str] | None = None) -> dict:
        hashes = hashes or ["a" * 64, "a" * 64]
        return {
            "runs": [{"token_ids_sha256_le_i32": digest} for digest in hashes],
            "statistics": {
                "decode_tokens_per_second": {"mean": 5.2, "median": 5.0},
                "process_storage_read_mib_per_generated_token": {"median": 0.25},
            },
            "process_memory": {"after_benchmark": {"rss": 1234}},
            "expert_cache_hits": 17,
            "expert_cache_misses": 3,
        }

    def test_summarizes_metrics_and_exact_token_parity(self):
        baseline = ["a" * 64, "a" * 64]
        row = sweep.result_row({"threads": 2, "cache_mib": 512, "context": 4096},
                               self.payload(), baseline)
        self.assertEqual(row["token_parity_vs_first_configuration"], "pass")
        self.assertEqual(row["decode_tokens_per_second_median"], 5.0)
        self.assertEqual(row["storage_read_mib_per_token_median"], 0.25)
        self.assertEqual(row["rss_after_benchmark_kib"], 1234)
        self.assertEqual(row["expert_cache_hits"], 17)

    def test_flags_token_change_and_missing_hash_as_quality_status(self):
        config = {"threads": 4, "cache_mib": 512, "context": 4096}
        changed = sweep.result_row(config, self.payload(["b" * 64, "b" * 64]), ["a" * 64] * 2)
        missing = sweep.result_row(config, {"runs": [{"generated_tokens": 4}]}, ["a" * 64] * 2)
        malformed = sweep.result_row(config, self.payload(["z" * 64, "z" * 64]), ["a" * 64] * 2)
        self.assertEqual(changed["token_parity_vs_first_configuration"], "fail")
        self.assertEqual(missing["token_parity_vs_first_configuration"], "inconclusive")
        self.assertEqual(malformed["token_parity_vs_first_configuration"], "inconclusive")


class CommandTests(unittest.TestCase):
    def test_command_is_exact_greedy_and_sets_all_swept_dimensions(self):
        command = sweep.command_for(
            Path("kiln"), Path("model.gguf"), {"threads": 4, "cache_mib": 0, "context": 32768},
            prompt="check cache", tokens=64, runs=3, warmup=1, batch=128, ubatch=64,
        )
        self.assertIn("--lazy-moe-experts", command)
        self.assertIn("--native-greedy", command)
        self.assertEqual(command[command.index("--threads") + 1], "4")
        self.assertEqual(command[command.index("--expert-cache-mb") + 1], "0")
        self.assertEqual(command[command.index("--ctx") + 1], "32768")
        self.assertNotIn("shell", command)


class ExecuteTests(unittest.TestCase):
    def make_args(self, root: Path) -> argparse.Namespace:
        model, binary = root / "model.gguf", root / "kiln"
        model.write_bytes(b"mock-model")
        binary.write_bytes(b"mock-binary")
        binary.chmod(0o755)
        return argparse.Namespace(
            model=model, kiln_bin=binary, out=root / "result", threads=[2, 4],
            cache_mib=[0], contexts=[1024], tokens=8, runs=2, warmup=0,
            batch=16, ubatch=8, prompt="hello",
            prompt_file=None, auto=False, plan_only=False,
        )

    def test_executes_matrix_and_writes_machine_readable_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = self.make_args(root)
            payload = {
                "runs": [{"token_ids_sha256_le_i32": "a" * 64},
                         {"token_ids_sha256_le_i32": "a" * 64}],
                "statistics": {"decode_tokens_per_second": {"mean": 4.5, "median": 4.4}},
                "process_memory": {"after_benchmark": {"rss": 2048}},
            }
            completed = subprocess.CompletedProcess(args=[], returncode=0,
                                                     stdout=json.dumps(payload), stderr="")
            with mock.patch.object(sweep.subprocess, "run", return_value=completed) as run:
                self.assertEqual(sweep.execute(args), 0)
            self.assertEqual(run.call_count, 2)
            summary = json.loads((args.out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "pass")
            self.assertEqual(summary["configuration_count"], 2)
            self.assertEqual(summary["results"][1]["token_parity_vs_first_configuration"], "pass")
            self.assertTrue((args.out / "summary.csv").is_file())
            self.assertTrue((args.out / "config-001.stderr.log").is_file())

    def test_stops_after_benchmark_failure_and_keeps_failure_record(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = self.make_args(root)
            failed = subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="OOM")
            with mock.patch.object(sweep.subprocess, "run", return_value=failed) as run:
                self.assertEqual(sweep.execute(args), 1)
            self.assertEqual(run.call_count, 1)
            summary = json.loads((args.out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "fail")
            self.assertEqual(summary["results"][0]["status"], "failed")
            self.assertEqual(summary["results"][1]["status"], "not_run_after_failure")

    def test_missing_token_hashes_are_inconclusive_not_a_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = self.make_args(root)
            payload = {"runs": [{"generated_tokens": 8}], "statistics": {}}
            completed = subprocess.CompletedProcess(args=[], returncode=0,
                                                     stdout=json.dumps(payload), stderr="")
            with mock.patch.object(sweep.subprocess, "run", return_value=completed):
                self.assertEqual(sweep.execute(args), 2)
            summary = json.loads((args.out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "inconclusive")

    def test_prompt_file_is_hashed_and_used_for_each_benchmark(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = self.make_args(root)
            prompt = root / "prompt.txt"
            prompt.write_text("long fixed input", encoding="utf-8")
            args.prompt_file = prompt
            args.threads = [2]
            payload = {"runs": [{"token_ids_sha256_le_i32": "a" * 64}],
                       "statistics": {"decode_tokens_per_second": {"median": 1.0}}}
            completed = subprocess.CompletedProcess(args=[], returncode=0,
                                                     stdout=json.dumps(payload), stderr="")
            with mock.patch.object(sweep.subprocess, "run", return_value=completed) as run:
                self.assertEqual(sweep.execute(args), 0)
            self.assertEqual(run.call_args.args[0][run.call_args.args[0].index("--prompt") + 1],
                             "long fixed input")
            summary = json.loads((args.out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["prompt_file_sha256"], sweep.hashlib.sha256(
                b"long fixed input").hexdigest())

    def test_plan_only_writes_a_resource_plan_without_binary_or_benchmark(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = self.make_args(root)
            args.kiln_bin.unlink()
            args.auto = True
            args.plan_only = True
            args.threads = args.cache_mib = args.contexts = None
            host = {"system": "Linux", "logical_cpus": 8, "physical_cpus": 4,
                    "memory": {"effective_headroom_bytes": 7 * 1024**3,
                               "host_available_bytes": 10 * 1024**3}}
            with mock.patch.object(sweep, "host_metadata", return_value=host), \
                 mock.patch.object(sweep.subprocess, "run") as run:
                self.assertEqual(sweep.execute(args), 0)
            run.assert_not_called()
            summary = json.loads((args.out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "planned")
            self.assertEqual(summary["configuration_count"],
                             len(summary["automatic_plan"]["configurations"]))
            self.assertEqual(summary["automatic_plan"]["expert_cache_limit_mib"], 1792)
            self.assertIsNone(summary["kiln_binary_sha256"])
            self.assertEqual(summary["results"], [])

    def test_refuses_to_overwrite_an_existing_output_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = self.make_args(root)
            args.out.mkdir()
            with self.assertRaisesRegex(ValueError, "already exists"):
                sweep.execute(args)


if __name__ == "__main__":
    unittest.main()
