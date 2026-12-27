"""`g4f agent`: multi-step plan, confirmed per command.

The model is faked here; a real own-local-model run needs the gpt4all
package plus a downloaded GGUF model, and real container GPU/VNC
behaviour needs the Android desktop container on a device -- neither
is covered. Environment detection is tested with injected probes.
"""
from __future__ import annotations

import io
import unittest

from g4f.cli.agent import (
    detect_environment,
    format_status,
    get_agent_parser,
    parse_plan,
    run_agent_args,
)
from g4f.cli.cmd import get_cmd_parser, run_cmd_args

__all__ = [
    "TestParsePlan",
    "TestDetectEnvironment",
    "TestAgentFlow",
]

PLAN = "STEP: list files\n$ ls\nSTEP: show disk\n$ df -h\n"


def fake_status(**overrides):
    env = {
        "G4F_CONTAINER": "1",
        "DISPLAY": ":1",
        "G4F_VNC_PORT": "5901",
        "G4F_NOVNC_DIR": "/usr/share/novnc",
    }
    env.update(overrides)
    present = {"/g4f-scripts", "/tmp/.X11-unix/X1", "/usr/share/novnc"}
    return detect_environment(
        env=env,
        path_exists=lambda path: path in present,
        which=lambda tool: f"/usr/bin/{tool}" if tool in ("Xvnc", "startxfce4") else None,
        glob_fn=lambda pattern: ["/dev/dri/card0"] if "dri/card" in pattern else [],
        connect_fn=lambda host, port: True,
    )


class TestParsePlan(unittest.TestCase):
    def test_step_dollar_format(self):
        steps = parse_plan(PLAN)
        self.assertEqual(
            [(s.description, s.command) for s in steps],
            [("list files", "ls"), ("show disk", "df -h")],
        )

    def test_json_plan(self):
        reply = '[{"step": "test", "command": "pytest -q"}, "echo done"]'
        steps = parse_plan(reply)
        self.assertEqual([s.command for s in steps], ["pytest -q", "echo done"])

    def test_description_colons_and_bare_dollar(self):
        steps = parse_plan("1. build :: make all\n$ echo ok\n")
        self.assertEqual([s.command for s in steps], ["make all", "echo ok"])
        self.assertEqual(steps[0].description, "build")

    def test_prose_is_not_a_plan(self):
        self.assertEqual(parse_plan("You should run the tests first."), [])

    def test_max_steps_caps_plan(self):
        reply = "".join(f"STEP: s{i}\n$ echo {i}\n" for i in range(5))
        self.assertEqual(len(parse_plan(reply, max_steps=2)), 2)

    def test_multiline_json_command_rejected(self):
        reply = '[{"step": "x", "command": "echo a\\nrm -rf /"}]'
        self.assertEqual(parse_plan(reply), [])

    def test_json_plan_with_trailing_bracket_prose(self):
        # A greedy regex used to swallow "[done]" and lose the plan.
        reply = '[{"step": "a", "command": "ls"}] note [done]'
        self.assertEqual([s.command for s in parse_plan(reply)], ["ls"])
        reply = '{"steps": [{"step": "a", "command": "ls"}]}'
        self.assertEqual([s.command for s in parse_plan(reply)], ["ls"])

    def test_control_characters_and_nonpositive_max_steps(self):
        reply = '[{"step": "x", "command": "ls\\rrm -rf x"}]'
        self.assertEqual(parse_plan(reply), [])
        self.assertEqual(parse_plan(PLAN, max_steps=0), [])
        self.assertEqual(parse_plan(PLAN, max_steps=-1), [])


class TestDetectEnvironment(unittest.TestCase):
    def test_android_desktop_container(self):
        status = fake_status()
        self.assertTrue(status.container)
        self.assertEqual(status.display, ":1")
        self.assertTrue(status.x_socket)
        self.assertEqual(status.vnc_port, 5901)
        self.assertTrue(status.vnc_reachable)
        self.assertTrue(status.novnc_present)
        self.assertIn("Xvnc", status.desktop_tools)
        self.assertTrue(status.gpu_detected)
        text = format_status(status)
        self.assertIn("Container: yes", text)
        self.assertIn("127.0.0.1:5901 (reachable)", text)
        self.assertIn("not proof", text)

    def test_bare_host_and_invalid_vnc_port(self):
        status = detect_environment(
            env={"G4F_VNC_PORT": "banana"},
            path_exists=lambda path: False,
            which=lambda tool: None,
            glob_fn=lambda pattern: [],
            connect_fn=lambda host, port: self.fail("must not probe"),
        )
        self.assertFalse(status.container)
        self.assertIsNone(status.display)
        self.assertIsNone(status.vnc_port)
        self.assertEqual(status.vnc_port_invalid, "banana")
        self.assertFalse(status.gpu_detected)
        self.assertIn("GPU: none detected", format_status(status))


class TestAgentFlow(unittest.TestCase):
    def run_agent(self, argv, reply=PLAN, answers=(), exit_codes=None):
        args = get_agent_parser().parse_args(argv)
        prompts, ran = [], []
        answers = iter(answers)
        exit_codes = iter(exit_codes or [])

        def ask_model(messages):
            prompts.append(messages)
            return reply

        def runner(command):
            ran.append(command)
            return next(exit_codes, 0), ""

        out = io.StringIO()
        code = run_agent_args(
            args,
            ask_model=ask_model,
            input_fn=lambda prompt: next(answers),
            runner=runner,
            out=out,
            status=fake_status(),
        )
        return code, out.getvalue(), prompts, ran

    def test_confirmed_step_runs_skipped_step_does_not(self):
        code, out, prompts, ran = self.run_agent(
            ["inspect", "the", "box"], answers=["y", ""]
        )
        self.assertEqual(code, 0)
        self.assertEqual(ran, ["ls"])
        self.assertIn("Plan (2 steps)", out)
        self.assertIn("1 executed, 1 skipped", out)
        # The prompt carries task + environment, so the model knows
        # about container/display/GPU instead of guessing.
        self.assertIn("Task: inspect the box", prompts[0][1]["content"])
        self.assertIn("Container: yes", prompts[0][1]["content"])

    def test_enter_skips_everything_by_default(self):
        code, _, _, ran = self.run_agent(["inspect"], answers=["", ""])
        self.assertEqual(code, 0)
        self.assertEqual(ran, [])

    def test_quit_stops_rest(self):
        code, out, _, ran = self.run_agent(["inspect"], answers=["y", "q"])
        self.assertEqual(code, 130)
        self.assertEqual(ran, ["ls"])
        self.assertIn("Stopped.", out)

    def test_dry_run_executes_and_asks_nothing(self):
        args = get_agent_parser().parse_args(["--dry-run", "inspect"])
        out = io.StringIO()
        code = run_agent_args(
            args,
            ask_model=lambda messages: PLAN,
            input_fn=lambda prompt: self.fail("dry run must not prompt"),
            runner=lambda command: self.fail("dry run must not execute"),
            out=out,
            status=fake_status(),
        )
        self.assertEqual(code, 0)
        self.assertIn("Dry run: nothing executed.", out.getvalue())

    def test_failure_stops_plan_unless_keep_going(self):
        code, out, _, ran = self.run_agent(
            ["inspect"], answers=["y", "y"], exit_codes=[3]
        )
        self.assertEqual(code, 3)
        self.assertEqual(ran, ["ls"])
        self.assertIn("Stopping the plan", out)

        code, _, _, ran = self.run_agent(
            ["--keep-going", "inspect"], answers=["y", "y"], exit_codes=[3, 0]
        )
        self.assertEqual(code, 3)
        self.assertEqual(ran, ["ls", "df -h"])

    def test_status_asks_no_model(self):
        args = get_agent_parser().parse_args(["--status"])
        out = io.StringIO()
        code = run_agent_args(
            args,
            ask_model=lambda messages: self.fail("status must not ask a model"),
            out=out,
            status=fake_status(),
        )
        self.assertEqual(code, 0)
        self.assertIn("VNC: 127.0.0.1:5901 (reachable)", out.getvalue())

    def test_no_task_is_usage_error(self):
        code, _, prompts, ran = self.run_agent([])
        self.assertEqual(code, 2)
        self.assertEqual(prompts, [])
        self.assertEqual(ran, [])

    def test_no_yes_flag_exists(self):
        with self.assertRaises(SystemExit):
            get_agent_parser().parse_args(["--yes", "x"])

    def test_cmd_agent_delegates_and_refuses_yes(self):
        ran = []
        args = get_cmd_parser().parse_args(["--agent", "inspect"])
        out = io.StringIO()
        code = run_cmd_args(
            args,
            ask_model=lambda messages: PLAN,
            input_fn=lambda prompt, answers=iter(["y", "y"]): next(answers),
            runner=lambda command: (ran.append(command), (0, ""))[1],
            out=out,
        )
        self.assertEqual(code, 0)
        self.assertEqual(ran, ["ls", "df -h"])

        args = get_cmd_parser().parse_args(["--agent", "--yes", "inspect"])
        code = run_cmd_args(
            args,
            ask_model=lambda messages: self.fail("must refuse before asking"),
            out=io.StringIO(),
        )
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
