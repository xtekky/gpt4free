"""``g4f doctor`` diagnostics: stdlib-only, read-only, no secret values.

The negative cases matter most: a missing core dependency and a broken
provider registry must be errors (exit 1), and secret/proxy-credential
values must not appear in either output form.
"""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from g4f.cli.doctor import get_doctor_parser, run_doctor_args
from g4f.doctor import exit_code, format_report, run_doctor

__all__ = ["TestDoctor", "TestDoctorCli"]

SECRET = "sk-doctor-test-secret-value"
PROXY = "http://proxyuser:proxypassword@proxy.example:8080"


def finder_for(present):
    return lambda name: object() if name in present else None


ALL_CORE = {"requests", "aiohttp", "brotli", "Crypto", "nest_asyncio2"}


class TestDoctor(unittest.TestCase):
    def report(self, environ=None, present=None, registry=(["Alpha", "Beta"], ["Gamma"])):
        return run_doctor(
            environ={} if environ is None else environ,
            spec_finder=finder_for(ALL_CORE if present is None else present),
            registry=registry,
        )

    def check(self, report, check_id):
        return next(c for c in report.checks if c.id == check_id)

    def test_healthy_minimum_install_exits_0(self):
        report = self.report()
        self.assertEqual(report.summary["error"], 0)
        self.assertTrue(report.ok)
        self.assertEqual(exit_code(report), 0)
        self.assertEqual(self.check(report, "python.version").status, "ok")
        self.assertEqual(self.check(report, "providers.registry").status, "ok")
        # Missing optional extras are info, never a failure.
        self.assertEqual(self.check(report, "extra.media").status, "info")

    def test_missing_core_dependency_is_error(self):
        report = self.report(present=ALL_CORE - {"aiohttp"})
        check = self.check(report, "dependency.aiohttp")
        self.assertEqual(check.status, "error")
        self.assertFalse(report.ok)
        self.assertEqual(exit_code(report), 1)

    def test_partial_extra_warns_and_strict_fails(self):
        report = self.report(present=ALL_CORE | {"fastapi"})
        self.assertEqual(self.check(report, "extra.api").status, "warn")
        self.assertEqual(exit_code(report), 0)
        self.assertEqual(exit_code(report, strict=True), 1)

    def test_shared_packages_do_not_make_an_extra_partial(self):
        # Pillow and BeautifulSoup came with the complete "gui" extra.
        report = self.report(present=ALL_CORE | {"flask", "werkzeug", "bs4", "PIL"})
        self.assertEqual(self.check(report, "extra.gui").status, "ok")
        for extra in ("search", "image", "files", "tray"):
            self.assertEqual(self.check(report, f"extra.{extra}").status, "info", extra)
        self.assertEqual(exit_code(report, strict=True), 0)

    def test_broken_registry_is_error(self):
        for registry in (
            ([], []),
            (["Alpha", "Alpha"], []),
            (["Alpha", "alpha"], []),  # collide after normalization
            (["Alpha"], ["Alpha"]),  # names/extra overlap
            ([""], []),
        ):
            report = self.report(registry=registry)
            self.assertEqual(
                self.check(report, "providers.registry").status, "error", registry
            )
            self.assertEqual(exit_code(report), 1)

    def test_secret_and_proxy_values_never_printed(self):
        environ = {"G4F_API_KEY": SECRET, "G4F_PROXY": PROXY, "HTTPS_PROXY": PROXY}
        report = self.report(environ=environ)
        for rendered in (format_report(report), json.dumps(report.to_dict())):
            self.assertNotIn(SECRET, rendered)
            self.assertNotIn("proxypassword", rendered)
            self.assertNotIn("proxyuser", rendered)
            self.assertNotIn("proxy.example", rendered)
        self.assertEqual(self.check(report, "env.G4F_API_KEY").details["state"], "set")
        proxy = self.check(report, "network.G4F_PROXY")
        self.assertEqual(proxy.status, "ok")
        self.assertEqual(proxy.details["scheme"], "http")
        self.assertTrue(proxy.details["has_credentials"])

    def test_env_presence_states(self):
        report = self.report(environ={"G4F_MODEL": "  ", "G4F_DEBUG": "1"})
        self.assertEqual(self.check(report, "env.G4F_MODEL").details["state"], "empty")
        self.assertEqual(self.check(report, "env.G4F_DEBUG").details["state"], "set")
        self.assertEqual(self.check(report, "env.G4F_PROVIDER").details["state"], "unset")

    def test_proxy_without_scheme_warns_and_no_proxy_is_info(self):
        report = self.report(environ={"G4F_PROXY": "proxy.example:8080"})
        self.assertEqual(self.check(report, "network.G4F_PROXY").status, "warn")
        report = self.report()
        self.assertEqual(self.check(report, "network.proxy").status, "info")

    def test_ca_bundle_existence_without_path_leak(self):
        report = self.report(environ={"G4F_CA_BUNDLE": "/nonexistent/secret-dir/ca.pem"})
        check = self.check(report, "network.G4F_CA_BUNDLE")
        self.assertEqual(check.status, "warn")
        self.assertNotIn("secret-dir", json.dumps(report.to_dict()))

    def test_report_is_json_serializable_with_summary(self):
        data = json.loads(json.dumps(self.report().to_dict()))
        self.assertIn("ok", data)
        self.assertEqual(
            sum(data["summary"].values()), len(data["checks"])
        )
        for check in data["checks"]:
            self.assertIn(check["status"], ("ok", "info", "warn", "error"))


class TestDoctorCli(unittest.TestCase):
    def run_cli(self, argv, environ=None):
        out = io.StringIO()
        with patch.dict("os.environ", environ or {}, clear=True):
            with redirect_stdout(out):
                code = run_doctor_args(get_doctor_parser().parse_args(argv))
        return code, out.getvalue()

    def test_human_output(self):
        code, out = self.run_cli([])
        self.assertIn("summary:", out)
        self.assertIn("providers registered", out)
        self.assertIn(code, (0, 1))  # depends on the host install

    def test_json_output_and_secret_masking(self):
        code, out = self.run_cli(
            ["--json"], environ={"G4F_API_KEY": SECRET, "G4F_PROXY": PROXY}
        )
        data = json.loads(out)
        self.assertIn("checks", data)
        self.assertNotIn(SECRET, out)
        self.assertNotIn("proxypassword", out)
        self.assertEqual(code, 0 if data["ok"] else 1)

    def test_main_dispatches_doctor_mode(self):
        from g4f.cli import main

        out = io.StringIO()
        with patch("sys.argv", ["g4f", "doctor", "--json"]):
            with redirect_stdout(out):
                with self.assertRaises(SystemExit) as ctx:
                    main()
        self.assertIn(ctx.exception.code, (0, 1))
        self.assertIn("checks", json.loads(out.getvalue()))


if __name__ == "__main__":
    unittest.main()
