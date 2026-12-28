"""BoxLite sandbox backend: mocked SDK, no KVM / network / image pull."""

import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

from g4f.mcp.sandbox import SandboxLimits, run_sandboxed_shell, sandbox_backend

__all__ = ["TestBoxliteBackend"]

ROOT = Path(__file__).resolve().parents[2]


def _fake_boxlite(result=None, error=None):
    module = types.ModuleType("boxlite")
    calls = {}

    class NetworkSpec:
        def __init__(self, outbound=None):
            self.outbound = outbound

    class OutboundNetworkSpec:
        def __init__(self, mode=None, allow_net=None):
            self.mode = mode
            self.allow_net = allow_net

    class SimpleBox:
        def __init__(self, **kwargs):
            calls["box_kwargs"] = kwargs

        async def __aenter__(self):
            if error is not None:
                raise error
            return self

        async def __aexit__(self, *exc):
            calls["closed"] = True
            return False

        async def exec(self, *args, **kwargs):
            calls["exec_args"] = args
            calls["exec_kwargs"] = kwargs
            return result

    module.SimpleBox = SimpleBox
    module.NetworkSpec = NetworkSpec
    module.OutboundNetworkSpec = OutboundNetworkSpec
    return module, calls


def _result(stdout="hi\n", stderr="", exit_code=0, error_message=None):
    return types.SimpleNamespace(stdout=stdout, stderr=stderr,
                                 exit_code=exit_code,
                                 error_message=error_message)


class TestBoxliteBackend(unittest.IsolatedAsyncioTestCase):
    def test_backend_selection(self):
        with mock.patch.dict(os.environ, {"G4F_SANDBOX_BACKEND": "boxlite"}):
            self.assertEqual(sandbox_backend(), "boxlite")
        # Rust launcher container-engine values keep the local executor.
        for value in ("docker", "podman", "", "local"):
            with mock.patch.dict(os.environ, {"G4F_SANDBOX_BACKEND": value}):
                self.assertEqual(sandbox_backend(), "local")

    async def test_boxlite_exec_no_network_telemetry_off(self):
        fake, calls = _fake_boxlite(_result())
        env = {"G4F_SANDBOX_BACKEND": "boxlite", "MY_API_KEY": "sekrit"}
        with mock.patch.dict(os.environ, env), \
                mock.patch.dict(sys.modules, {"boxlite": fake}):
            os.environ.pop("BOXLITE_TELEMETRY", None)
            r = await run_sandboxed_shell(
                "echo hi", ".",
                SandboxLimits(timeout=5, memory_mb=256, allow_network=False))
            self.assertEqual(os.environ.get("BOXLITE_TELEMETRY"), "off")
        self.assertEqual(r["backend"], "boxlite")
        self.assertEqual(r["stdout"], "hi\n")
        self.assertTrue(r["network_isolated"])
        self.assertTrue(calls["closed"])
        self.assertEqual(calls["box_kwargs"]["image"], "python:slim")
        self.assertEqual(calls["box_kwargs"]["memory_mib"], 256)
        self.assertEqual(calls["box_kwargs"]["network"].outbound.mode, "disabled")
        self.assertEqual(calls["box_kwargs"]["volumes"][0][1], "/workspace")
        self.assertEqual(calls["exec_args"], ("sh", "-c", "echo hi"))
        self.assertEqual(calls["exec_kwargs"]["timeout"], 5.0)
        self.assertEqual(calls["exec_kwargs"]["cwd"], "/workspace")
        self.assertNotIn("MY_API_KEY", calls["exec_kwargs"]["env"])

    async def test_telemetry_explicit_setting_kept(self):
        fake, _ = _fake_boxlite(_result())
        env = {"G4F_SANDBOX_BACKEND": "boxlite", "BOXLITE_TELEMETRY": "on"}
        with mock.patch.dict(os.environ, env), \
                mock.patch.dict(sys.modules, {"boxlite": fake}):
            await run_sandboxed_shell("true", ".", SandboxLimits(timeout=5))
            self.assertEqual(os.environ.get("BOXLITE_TELEMETRY"), "on")

    async def test_output_truncated_and_timeout(self):
        fake, _ = _fake_boxlite(_result(stdout="x" * 5000, exit_code=-15))
        with mock.patch.dict(os.environ, {"G4F_SANDBOX_BACKEND": "boxlite"}), \
                mock.patch.dict(sys.modules, {"boxlite": fake}):
            r = await run_sandboxed_shell(
                "sleep 99", ".",
                SandboxLimits(timeout=1, max_output_bytes=100))
        self.assertTrue(r["timed_out"])
        self.assertLess(len(r["stdout"]), 200)
        self.assertIn("truncated", r["stdout"])

    async def test_fallback_when_boxlite_missing(self):
        env = {"G4F_SANDBOX_BACKEND": "boxlite"}
        with mock.patch.dict(os.environ, env), \
                mock.patch.dict(sys.modules, {"boxlite": None}):
            r = await run_sandboxed_shell("echo local", ".",
                                          SandboxLimits(timeout=5))
        self.assertEqual(r["backend"], "local")
        self.assertIn("boxlite", r["backend_fallback"])
        self.assertIn("local", r["stdout"])

    async def test_fallback_when_no_kvm(self):
        fake, _ = _fake_boxlite(error=RuntimeError("KVM not available"))
        with mock.patch.dict(os.environ, {"G4F_SANDBOX_BACKEND": "boxlite"}), \
                mock.patch.dict(sys.modules, {"boxlite": fake}):
            r = await run_sandboxed_shell("echo local", ".",
                                          SandboxLimits(timeout=5))
        self.assertEqual(r["backend"], "local")
        self.assertIn("KVM", r["backend_fallback"])
        self.assertIn("local", r["stdout"])

    async def test_local_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("G4F_SANDBOX_BACKEND", None)
            r = await run_sandboxed_shell("echo local", ".",
                                          SandboxLimits(timeout=5))
        self.assertEqual(r["backend"], "local")
        self.assertNotIn("backend_fallback", r)

    def test_extra_and_docs(self):
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("boxlite = [", pyproject)
        docs = (ROOT / "docs" / "environment-variables.md").read_text(
            encoding="utf-8")
        for name in ("G4F_SANDBOX_BACKEND", "G4F_BOXLITE_IMAGE",
                     "BOXLITE_TELEMETRY"):
            self.assertIn(name, docs)


if __name__ == "__main__":
    unittest.main()
