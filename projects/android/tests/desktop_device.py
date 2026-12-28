#!/usr/bin/env python3
"""Install the desktop in the real app over adb: phone, emulator or Waydroid.

    projects/android/tests/desktop_device.py app-debug.apk [--serial S] [--out DIR]

Taps "Desktop" and "Install" like a user, waits for the setup, checks that the
container is provisioned (its g4f API answers) and that the app itself reports
the desktop as installed, then reads the picture that the Desktop tab would
show. Needs a debug APK (run-as), built for the device:
x86_64 devices need -PcontainerPythonAbi=x86_64.

An installed app is left alone unless --replace is given: that deletes the app
with its container and all data.
"""
import argparse
import http.client
import json
import re
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

PACKAGE = "dev.g4f.android"
FILES = "files/container/scripts"
LOCAL_PORT = 21337


class Device:
    def __init__(self, serial: str | None) -> None:
        self.base = ["adb", *(["-s", serial] if serial else [])]

    def adb(self, *args: str, check: bool = True, timeout: float = 120) -> str:
        result = subprocess.run([*self.base, *args], capture_output=True, timeout=timeout)
        if check and result.returncode:
            raise RuntimeError(f"adb {' '.join(args[:3])}: {(result.stderr or result.stdout).decode(errors='replace').strip()}")
        return result.stdout.decode(errors="replace")

    def app_file(self, name: str) -> str:
        return self.adb("exec-out", f"run-as {PACKAGE} cat {FILES}/{name} 2>/dev/null", check=False)

    def nodes(self) -> list[dict[str, str]]:
        """Visible UI elements; empty while the screen does not settle."""
        text = self.adb("exec-out", "uiautomator dump /dev/tty 2>/dev/null", check=False)
        match = re.search(r"<\?xml.*</hierarchy>", text, re.S)
        return [dict(node.attrib) for node in ET.fromstring(match[0]).iter("node")] if match else []

    def find(self, cls: str, text: str, seconds: float = 60) -> dict[str, str]:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            for node in self.nodes():
                if node["class"].endswith(cls) and node["text"].lower() == text.lower():
                    return node
            time.sleep(2)
        raise RuntimeError(f'no {cls} "{text}" on the screen')

    def tap(self, node: dict[str, str]) -> None:
        left, top, right, bottom = map(int, re.findall(r"\d+", node["bounds"]))
        self.adb("shell", "input", "tap", str((left + right) // 2), str((top + bottom) // 2))


def check_api(url: str, seconds: float = 180) -> None:
    """Wait for the g4f API in the container: Python and g4f work there."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                models = json.load(response)["data"]
            break
        except (OSError, http.client.HTTPException, ValueError, KeyError) as error:
            if time.monotonic() > deadline:
                raise RuntimeError(f"the g4f API in the container does not answer: {error}") from None
            time.sleep(3)
    if not models:
        raise RuntimeError("the g4f API in the container has no models")
    print(f"ok   the g4f API in the container lists {len(models)} models")


def run(device: Device, options: argparse.Namespace) -> None:
    if PACKAGE in device.adb("shell", "pm", "list", "packages", PACKAGE):
        if not options.replace:
            raise RuntimeError("G4F is already installed; --replace deletes it with all its data")
        device.adb("uninstall", PACKAGE)
    print(f"device: {device.adb('shell', 'getprop', 'ro.product.cpu.abilist').strip()}, "
          f"Android {device.adb('shell', 'getprop', 'ro.build.version.release').strip()}")
    # -g: grant permissions, so that no dialog covers the buttons.
    device.adb("install", "-g", str(options.apk), timeout=600)
    device.adb("shell", "input", "keyevent", "KEYCODE_WAKEUP")
    device.adb("shell", "am", "start", "-n", f"{PACKAGE}/.container.ContainerActivity")

    checkbox = device.find("CheckBox", "Desktop")
    if checkbox["checked"] != "true":
        device.tap(checkbox)
        time.sleep(1)
        if device.find("CheckBox", "Desktop")["checked"] != "true":
            raise RuntimeError("the Desktop checkbox did not react")
    device.tap(device.find("Button", "Install"))
    print("tapped Desktop + Install")

    started = time.monotonic()
    shown = ""
    while True:
        # The app's own verdict, not only the script's marker: it used to say
        # "incomplete" for desktops that were installed.
        texts = [node["text"] for node in device.nodes() if node["text"]]
        state = texts[0] if texts else ""
        if state and state != shown:
            shown = state
            print(f"{time.monotonic() - started:5.0f}s  {state}")
        if any("desktop installed" in text for text in texts):
            break
        problem = next((t for t in texts if re.search(r"(Desktop setup|Provisioning|Install) (failed|incomplete)", t)), "")
        if problem:
            raise RuntimeError(problem)
        if not device.adb("shell", "pidof", PACKAGE, check=False).strip():
            raise RuntimeError("the app is not running any more")
        if time.monotonic() - started > options.timeout:
            raise RuntimeError(f"not finished after {options.timeout}s, last state: {shown}")
        time.sleep(5)
    if not device.app_file(".provisioned-base"):
        raise RuntimeError("the container is not provisioned")
    if not device.app_file(".provisioned-desktop"):
        raise RuntimeError("the app reports a desktop, but its setup did not finish")
    print(f"ok   the app reports: {shown}")

    device.adb("forward", f"tcp:{LOCAL_PORT}", "tcp:1337")
    try:
        check_api(f"http://127.0.0.1:{LOCAL_PORT}/v1/models")
        subprocess.run([sys.executable, str(Path(__file__).with_name("rfb_screenshot.py")),
                        f"ws://127.0.0.1:{LOCAL_PORT}/desktop/websockify",
                        str(options.out / "desktop.png"), "180"], check=True)
    except subprocess.CalledProcessError:
        raise RuntimeError("the desktop does not show a picture") from None
    finally:
        device.adb("forward", "--remove", f"tcp:{LOCAL_PORT}", check=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("apk", type=Path)
    parser.add_argument("--serial")
    parser.add_argument("--out", type=Path, default=Path("desktop-device-test"))
    parser.add_argument("--timeout", type=int, default=1500, help="seconds for the whole setup")
    parser.add_argument("--replace", action="store_true", help="delete an installed app and its data first")
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=True)
    device = Device(options.serial)
    try:
        device.adb("get-state")
    except RuntimeError as error:
        print(f"FAIL: {error}")
        return 1
    try:
        run(device, options)
        print("PASS: desktop installed and shown")
        return 0
    except (RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"FAIL: {error}")
        return 1
    finally:
        for name in ("provision-base.log", "provision-desktop.log", "desktop.log"):
            (options.out / name).write_text(device.app_file(name), encoding="utf-8")
        (options.out / "logcat.txt").write_text(device.adb("logcat", "-d", "-t", "3000", check=False), encoding="utf-8")
        with open(options.out / "app.png", "wb") as file:
            subprocess.run([*device.base, "exec-out", "screencap", "-p"], stdout=file, check=False)


if __name__ == "__main__":
    sys.exit(main())
