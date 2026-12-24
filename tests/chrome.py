"""Drive an installed Chrome with real mouse and keyboard events, using only the standard library.

Chrome talks over two pipes (--remote-debugging-pipe), so no driver or package is needed.
"""

import json
import os
import select
import shutil
import subprocess
import tempfile
import time

CHROME = next((path for path in map(shutil.which, ("google-chrome", "chromium", "chromium-browser")) if path), None)
KEYS = {"Enter": (13, "\r"), "Escape": (27, ""), "Delete": (46, ""), "Backspace": (8, ""), "ArrowRight": (39, ""), "ArrowLeft": (37, "")}
CONTROL, SHIFT = 2, 8


class Chrome:
    def __init__(self, width=1400, height=900):
        self.profile = tempfile.mkdtemp(prefix="chrome-test-")
        read_commands, self._write = os.pipe()
        self._read, write_answers = os.pipe()

        def connect():
            # Chrome reads commands from descriptor 3 and answers on 4.
            commands, answers = os.dup(read_commands), os.dup(write_answers)
            os.dup2(commands, 3)
            os.dup2(answers, 4)
            # When a copy already has the right number, dup2 leaves it marked to close on start.
            os.set_inheritable(3, True)
            os.set_inheritable(4, True)

        self.process = subprocess.Popen(
            [CHROME, "--headless=new", "--remote-debugging-pipe", f"--user-data-dir={self.profile}", f"--window-size={width},{height}",
             "--no-first-run", "--disable-gpu", "--disable-extensions", "--disable-background-networking",
             # The pages may only reach the test server.
             "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1", "about:blank"],
            close_fds=False, preexec_fn=connect, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.close(read_commands)
        os.close(write_answers)
        self._buffer, self._number, self._session, self.errors, self.dialogs = b"", 0, None, [], []
        targets = self.call("Target.getTargets")["targetInfos"]
        page = next(item["targetId"] for item in targets if item["type"] == "page")
        self._session = self.call("Target.attachToTarget", targetId=page, flatten=True)["sessionId"]
        for domain in ("Page", "Runtime"):
            self.call(f"{domain}.enable")
        self.call("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=False)

    def close(self):
        self.process.terminate()
        try:
            self.process.wait(10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        os.close(self._write)
        os.close(self._read)
        shutil.rmtree(self.profile, ignore_errors=True)

    def call(self, method, **params):
        self._number += 1
        number = self._number
        message = {"id": number, "method": method, "params": params}
        if self._session:
            message["sessionId"] = self._session
        os.write(self._write, json.dumps(message).encode() + b"\0")
        deadline = time.monotonic() + 20
        while True:
            answer = self._receive(deadline, method)
            if answer.get("id") == number:
                if "error" in answer:
                    raise RuntimeError(f"{method}: {answer['error']['message']}")
                return answer["result"]
            if answer.get("method") == "Runtime.exceptionThrown":
                detail = answer["params"]["exceptionDetails"]
                self.errors.append(detail.get("exception", {}).get("description") or detail["text"])
            if answer.get("method") == "Page.javascriptDialogOpening":
                self.dialogs.append(answer["params"]["type"])

    def _receive(self, deadline, method):
        while b"\0" not in self._buffer:
            if not select.select([self._read], [], [], max(0, deadline - time.monotonic()))[0]:
                raise TimeoutError(f"Chrome did not answer {method}.")
            data = os.read(self._read, 1 << 20)
            if not data:
                raise RuntimeError("Chrome stopped.")
            self._buffer += data
        message, self._buffer = self._buffer.split(b"\0", 1)
        return json.loads(message)

    def run(self, script):
        result = self.call("Runtime.evaluate", expression=script, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"].get("exception", {}).get("description") or "Script failed.")
        return result["result"].get("value")

    def wait(self, script, seconds=10):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            value = self.run(script)
            if value:
                return value
            time.sleep(0.03)
        raise AssertionError(f"Did not happen in {seconds} s: {script}")

    def open(self, url):
        self.call("Page.navigate", url=url)
        self.wait("document.readyState === 'complete'")

    def mouse(self, kind, x, y, button="left", clicks=1):
        held = {"left": 1, "right": 2, "none": 0}[button]
        self.call("Input.dispatchMouseEvent", type=f"mouse{kind}", x=x, y=y, button=button if kind != "Moved" else "none",
                  buttons=held if kind != "Released" else 0, clickCount=clicks if kind != "Moved" else 0)

    def click(self, x, y, button="left"):
        self.mouse("Moved", x, y, "none")
        self.mouse("Pressed", x, y, button)
        self.mouse("Released", x, y, button)

    def drag(self, start, end):
        self.mouse("Moved", *start, "none")
        self.mouse("Pressed", *start)
        for step in (0.3, 0.7, 1):
            self.mouse("Moved", *(a + (b - a) * step for a, b in zip(start, end)), "left")
        self.mouse("Released", *end)

    def press(self, key, modifiers=0):
        code, text = KEYS[key] if key in KEYS else (ord(key.upper()), key)
        text = "" if modifiers & CONTROL else text
        self.call("Input.dispatchKeyEvent", type="keyDown", key=key, windowsVirtualKeyCode=code, text=text, modifiers=modifiers)
        self.call("Input.dispatchKeyEvent", type="keyUp", key=key, windowsVirtualKeyCode=code, modifiers=modifiers)
