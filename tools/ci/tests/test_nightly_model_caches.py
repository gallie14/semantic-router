"""Only scheduled qualification skips the two full model archives."""

import unittest
from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parents[3] / ".github" / "workflows"


class NightlyModelCacheTests(unittest.TestCase):
    def test_model_archive_cache_is_limited_to_non_scheduled_runs(self):
        for workflow, job_id, path in (
            ("test-platform.yml", "contracts", "models/"),
            ("performance-test.yml", "component-benchmarks", ".cache/model-runtime"),
        ):
            with self.subTest(workflow=workflow):
                jobs = yaml.safe_load((WORKFLOWS / workflow).read_text())["jobs"]
                job = jobs[job_id]
                caches = [
                    step
                    for step in job["steps"]
                    if step.get("uses", "").startswith("actions/cache@")
                    and step.get("with", {}).get("path") == path
                ]
                self.assertEqual(len(caches), 1)
                self.assertEqual(caches[0].get("if"), "github.event_name != 'schedule'")
                if job_id == "component-benchmarks":
                    self.assertEqual(
                        job["env"]["VLLM_SRUN_CACHE_DIR"],
                        "${{ github.workspace }}/.cache/model-runtime",
                    )
