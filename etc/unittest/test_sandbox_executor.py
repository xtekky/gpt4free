import os
import unittest
from unittest import mock

from g4f.mcp.sandbox import SandboxLimits, run_sandboxed_shell, scrubbed_env
from g4f.mcp.pa_provider import execute_safe_code
from g4f.mcp.tools import PythonExecuteTool, ShellExecuteTool

__all__ = ["TestSandboxExecutor", "TestSandboxPythonNetwork"]


@unittest.skipIf(os.name == "nt", "POSIX shell required")
class TestSandboxExecutor(unittest.IsolatedAsyncioTestCase):
    async def test_output_capped_streaming(self):
        limits = SandboxLimits(timeout=10, max_output_bytes=1000)
        r = await run_sandboxed_shell("python3 -c \"print('x'*200000)\"", ".", limits)
        self.assertLess(len(r["stdout"]), 2000)
        self.assertIn("truncated", r["stdout"])

    async def test_timeout_kills(self):
        r = await run_sandboxed_shell("sleep 10", ".", SandboxLimits(timeout=0.5))
        self.assertTrue(r.get("timed_out"))

    async def test_env_secrets_scrubbed(self):
        with mock.patch.dict(os.environ, {"MY_API_KEY": "sekrit", "PATH": os.environ["PATH"]}):
            r = await run_sandboxed_shell("echo \"[$MY_API_KEY]\"", ".", SandboxLimits(timeout=5))
        self.assertNotIn("sekrit", r["stdout"])
        self.assertNotIn("MY_API_KEY", scrubbed_env())

    async def test_memory_limit(self):
        limits = SandboxLimits(timeout=15, memory_mb=128)
        r = await run_sandboxed_shell(
            "python3 -c \"x=bytearray(600*1024*1024); print(len(x))\"", ".", limits)
        self.assertNotEqual(r["exit_code"], 0)

    async def test_no_network_option(self):
        r = await run_sandboxed_shell(
            "python3 -c \"import socket; socket.create_connection(('1.1.1.1',53),2); print('connected')\"",
            ".", SandboxLimits(timeout=10, allow_network=False))
        if not r.get("network_isolated"): self.skipTest("network isolation (unshare) unavailable")
        self.assertNotIn("connected", r["stdout"])

    def test_limits_only_tighten(self):
        with mock.patch.dict(os.environ, {"G4F_SANDBOX_MEMORY_MB": "256",
                                          "G4F_SANDBOX_ALLOW_NETWORK": "0"}):
            limits = SandboxLimits.from_env(allow_network=True, memory_mb=4096)
        self.assertEqual(limits.memory_mb, 256)
        self.assertFalse(limits.allow_network)

    async def test_shell_tool_no_network_arg(self):
        tool = ShellExecuteTool()
        self.assertIn("allow_network", tool.input_schema["properties"])
        r = await tool.execute({"command": "echo hi", "allow_network": False})
        self.assertIn("hi", r["stdout"])


class TestSandboxPythonNetwork(unittest.IsolatedAsyncioTestCase):
    def test_no_network_blocks_modules(self):
        r = execute_safe_code("import urllib.request", allow_network=False)
        self.assertFalse(r.success)
        r = execute_safe_code("import math\nresult = 1", allow_network=False)
        self.assertTrue(r.success)

    def test_code_size_cap(self):
        r = execute_safe_code("x=1\n" + "#pad\n" * 60000)
        self.assertFalse(r.success)

    async def test_safe_mode_python_no_network(self):
        tool = PythonExecuteTool(safe_mode=True)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("G4F_SANDBOX_ALLOW_NETWORK", None)
            r = await tool.execute({"code": "import requests"})
        self.assertFalse(r["success"])
