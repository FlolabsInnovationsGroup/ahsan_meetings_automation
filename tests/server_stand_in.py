"""A server to run the deploy scripts on, on any computer with bash: a clone of a
small repo with our deploy/ folder, and stand-ins for docker, aws and what else the
scripts call. Every call of a stand-in is written down."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# What the scripts ask docker, answered from small files: which image has which name, which one
# the app's container runs, and which images never become healthy.
DOCKER = '''
import pathlib, sys
here = pathlib.Path(__file__).parent / "docker-state"
here.mkdir(exist_ok=True)
args = sys.argv[1:]
line = " ".join(args)
def read(name, default=""):
    path = here / name
    return path.read_text().strip() if path.exists() else default
def write(name, value):
    (here / name).write_text(value)
def named(name):
    return read("tag-" + name.split(":")[1]) if name.startswith("highlight-cutter:") else name
if line.startswith("compose ps -q --status running app"):
    print("app1" if read("running") else "", end="")
elif line.startswith("compose ps -aq app"):
    print("app1" if read("container") else "", end="")
elif line.startswith("compose ps -aq caddy"):
    print("caddy1")
elif args[0] == "inspect":
    image, what = read("container"), args[2]
    healthy = image and image not in read("sick").split()
    if args[3] == "caddy1":
        print("running")
    elif not image:
        sys.exit(1)
    elif what == "{{.Image}}":
        print(image)
    elif "exit code" in what:
        print("restarting, exit code 1, out of memory false, restarts 4")
    else:
        print("running healthy" if healthy else "running unhealthy")
elif line.startswith("image inspect"):
    found = named(args[-1])
    print(found) if found else sys.exit(1)
elif args[0] == "tag":
    write("tag-" + args[2].split(":")[1], named(args[1]))
elif line.startswith("compose build"):
    if read("build-fails"):
        sys.exit(1)
    write("tag-latest", read("next", "image-new"))
elif line.startswith("compose run") and "caddy validate" in line:
    text = pathlib.Path("deploy/Caddyfile").read_text()
    sys.exit(1 if "BROKEN" in text else 0)
elif line.startswith("compose up") and "caddy" not in args:
    write("container", read("tag-latest"))
elif line.startswith("compose exec"):
    sys.exit(int(read("exec", "0")))
'''


def find_bash() -> str:
    """The bash this test may use: never the one that starts a Linux beside Windows."""
    bash = shutil.which("bash")
    if bash and os.name == "nt" and "system32" in bash.lower():
        bash = None
    if bash is None:
        pytest.skip("no bash here")
    return bash


def as_server_path(path: Path) -> str:
    """The way a script on the server writes it (Git Bash: C:/x is /c/x)."""
    text = path.as_posix()
    return f"/{text[0].lower()}{text[2:]}" if os.name == "nt" else text


class Server:
    def __init__(self, tmp: Path) -> None:
        self.bash = find_bash()
        self.tmp = tmp
        self.bin = tmp / "bin"
        self.bin.mkdir()
        self.calls_file = tmp / "calls"
        self.data = tmp / "data"
        (self.data / "state").mkdir(parents=True)
        self.lock_dir, self.flobrain = tmp / "locks", tmp / "flobrain"
        self.program("docker", DOCKER)
        self.program("sleep", "")
        self.program("aws", "")
        if os.name == "nt":
            self.program("flock", "import pathlib, sys\nsys.exit((pathlib.Path(__file__).parent / 'locked').exists() "
                                  "and '-w' in sys.argv)")
        self.program("python3", "", real=True)

        self.origin, self.dir = tmp / "origin", tmp / "server"
        self.origin.mkdir()
        self.git(self.origin, "init", "-q", "-b", "main")
        shutil.copytree(ROOT / "deploy", self.origin / "deploy")
        (self.origin / "ledger").mkdir()
        shutil.copyfile(ROOT / "ledger" / "safe_copy.py", self.origin / "ledger" / "safe_copy.py")
        shutil.copyfile(ROOT / ".gitignore", self.origin / ".gitignore")
        self.release("one")
        self.git(tmp, "clone", "-q", str(self.origin), str(self.dir))

    # ---------------------------------------------------------------- setting it up
    def program(self, name: str, code: str, real: bool = False) -> None:
        """A program of this name first on PATH: notes its arguments, then runs `code`."""
        python = Path(sys.executable).as_posix()
        if real:
            text = f'#!/bin/sh\nexec "{python}" "$@"\n'
        else:
            (self.bin / f"{name}.py").write_text(code, encoding="utf-8")
            text = (f'#!/bin/sh\nprintf \'%s\\n\' "{name} $*" >> "{self.calls_file.as_posix()}"\n'
                    f'exec "{python}" "{(self.bin / name).as_posix()}.py" "$@"\n')
        path = self.bin / name
        path.write_text(text, encoding="utf-8", newline="\n")
        path.chmod(0o755)

    def docker(self, **state: str) -> None:
        folder = self.bin / "docker-state"
        folder.mkdir(exist_ok=True)
        for name, value in state.items():
            (folder / name.replace("_", "-")).write_text(value)

    def docker_has(self, name: str) -> str:
        path = self.bin / "docker-state" / name
        return path.read_text().strip() if path.exists() else ""

    def git(self, where: Path, *args: str) -> str:
        env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
        return subprocess.run(
            ["git", "-c", "user.name=T", "-c", "user.email=t@example.com", "-c", "core.autocrlf=false", *args],
            cwd=where, env=env, check=True, capture_output=True, text=True).stdout.strip()

    def release(self, name: str, **files: str) -> str:
        """A new commit on GitHub's main; its id."""
        (self.origin / "RELEASE").write_text(name)
        for path, text in files.items():
            (self.origin / path.replace("__", "/")).write_text(text, encoding="utf-8", newline="\n")
        self.git(self.origin, "add", "-A")
        self.git(self.origin, "commit", "-q", "-m", name)
        return self.git(self.origin, "rev-parse", "HEAD")

    def other_services(self, **scripts: str) -> None:
        """The hub's checkout with these deploy scripts (bash), and the shared lock folder."""
        folder = self.flobrain / "buddy-hub" / "deploy"
        folder.mkdir(parents=True, exist_ok=True)
        self.lock_dir.mkdir(exist_ok=True)
        for name, code in scripts.items():
            script = folder / (name.replace("_", "-") + ".sh")
            script.write_text(f'#!/bin/bash\necho "{script.stem} $*" >> "{self.calls_file.as_posix()}"\n{code}\n',
                              encoding="utf-8", newline="\n")

    # ---------------------------------------------------------------- running it
    def run(self, script: str, *args: str, **env: str) -> subprocess.CompletedProcess:
        full = {k: v for k, v in os.environ.items() if k != "DATA_DIR"}
        full |= {"PATH": str(self.bin) + os.pathsep + full.get("PATH", ""), "DATA_DIR": as_server_path(self.data),
                 "FLOBRAIN_STATE_DIR": as_server_path(self.lock_dir), "FLOBRAIN_DIR": as_server_path(self.flobrain),
                 "HEALTH_TRIES": "2", "HEALTH_STEP_S": "0", "WAIT_STEP_S": "0", "LOCK_WAIT_S": "1",
                 "GIT_CONFIG_GLOBAL": os.devnull, "PYTHONUTF8": "1", **env}
        return subprocess.run([self.bash, f"deploy/{script}", *args], check=False, cwd=self.dir, env=full,
                              capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL, timeout=180)

    def calls(self) -> list[str]:
        return self.calls_file.read_text(encoding="utf-8").splitlines() if self.calls_file.exists() else []

    def commit(self) -> str:
        return self.git(self.dir, "rev-parse", "HEAD")
