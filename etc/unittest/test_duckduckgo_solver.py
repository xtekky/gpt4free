import base64
import importlib
import shutil
import unittest
from unittest.mock import AsyncMock, Mock, patch


duckduckgo = importlib.import_module("g4f.Provider.free.DuckDuckGo")


def challenge(source):
    return base64.b64encode(source.encode()).decode()


class DuckDuckGoSolverTest(unittest.IsolatedAsyncioTestCase):
    async def test_prefers_pythonmonkey(self):
        solve = AsyncMock(return_value={"client_hashes": [123]})
        pm = Mock()
        pm.eval.side_effect = lambda source: solve if source == "solveChallenge" else None
        with patch.dict("sys.modules", {"pythonmonkey": pm}), \
                patch.object(duckduckgo, "_solver_ready", False), \
                patch.object(duckduckgo.shutil, "which") as which:
            result, _ = await duckduckgo._solve(challenge("ignored"), {})

        self.assertEqual(result["client_hashes"], ["123"])
        which.assert_not_called()
        solve.assert_awaited_once()

    async def test_falls_back_to_nodejs_executable(self):
        solve_node = AsyncMock(return_value={"client_hashes": ["hash"]})
        with patch.dict("sys.modules", {"pythonmonkey": None}), \
                patch.object(duckduckgo.shutil, "which", side_effect=[None, "/bin/nodejs"]), \
                patch.object(duckduckgo, "_solve_with_node", solve_node):
            result, _ = await duckduckgo._solve(challenge("source"), {"platform": "test"})

        self.assertEqual(result["client_hashes"], ["hash"])
        solve_node.assert_awaited_once_with("/bin/nodejs", "source", {"platform": "test"})

    async def test_missing_runtime_explains_installation(self):
        with patch.dict("sys.modules", {"pythonmonkey": None}), \
                patch.object(duckduckgo.shutil, "which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "sandbox-cli install nodejs"):
                await duckduckgo._solve(challenge("source"), {})

    @unittest.skipUnless(shutil.which("node") or shutil.which("nodejs"), "Node.js not installed")
    async def test_node_executes_challenge_and_reports_errors(self):
        source = """Promise.resolve({
            client_hashes: [navigator.platform, 42],
            server_hashes: ['server'], signals: {agent: navigator.userAgent},
            meta: {tag: __DDG_BE_VERSION__}
        })"""
        with patch.dict("sys.modules", {"pythonmonkey": None}):
            result, duration = await duckduckgo._solve(
                challenge(source), {"platform": "test-☃", "feTag": "test-tag"}
            )
            self.assertEqual(result["client_hashes"], ["test-☃", "42"])
            self.assertEqual(result["server_hashes"], ["server"])
            self.assertEqual(result["signals"]["agent"], duckduckgo.USER_AGENT)
            self.assertEqual(result["meta"], {"tag": "test-tag"})
            self.assertTrue(15 <= duration <= 120)

            with self.assertRaisesRegex(RuntimeError, "challenge returned invalid payload"):
                await duckduckgo._solve(challenge("({})"), {})
