"""deploy/Caddyfile in a real Caddy, with one stand-in for all four services behind it.
Needs Docker, or a Caddy program named in CADDY_BIN: skipped without either, an error when
REQUIRE_DOCKER is set (CI)."""

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import uuid

import httpx
import pytest

from tests.server_stand_in import ROOT

CADDYFILE = ROOT / "deploy" / "Caddyfile"
SECRETS = {name: f"front-door-secret-of-{name}" for name in ("hub", "social", "growth")}
SECRET = SECRETS["hub"]

# Answers with what it was sent, and how many bytes of a body arrived.
UPSTREAM = r'''
import http.server, json
class Echo(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def answer(self):
        left, got = int(self.headers.get("Content-Length") or 0), 0
        while self.headers.get("Transfer-Encoding") == "chunked":
            size = int(self.rfile.readline().strip() or b"0", 16)
            got += len(self.rfile.read(size)); self.rfile.readline()
            if not size:
                break
        while left:
            chunk = self.rfile.read(min(left, 1 << 20))
            if not chunk:
                break
            left -= len(chunk); got += len(chunk)
        body = json.dumps({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                           "bytes": got}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    do_GET = do_POST = answer
    def log_message(self, *a): pass
http.server.ThreadingHTTPServer(("0.0.0.0", PORT), Echo).serve_forever()
'''


def docker(*args: str, **kwargs) -> str:
    return subprocess.run(["docker", *args], check=True, capture_output=True, text=True, encoding="utf-8",
                          timeout=300, **kwargs).stdout.strip()


def need_docker() -> None:
    try:
        ok = shutil.which("docker") and subprocess.run(
            ["docker", "info"], check=False, capture_output=True, timeout=20).returncode == 0
    except subprocess.TimeoutExpired:
        ok = False
    if not ok:
        if os.environ.get("REQUIRE_DOCKER"):
            pytest.fail("Docker does not answer, and REQUIRE_DOCKER is set")
        pytest.skip("Docker is not running")


def caddy_image() -> str:
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    return re.search(r"image: (caddy:\d+\.\d+\.\d+@sha256:[0-9a-f]{64})$", text, re.MULTILINE).group(1)


def python_image() -> str:
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    return re.search(r"^FROM (python:3\.\d+\.\d+-\S+@sha256:[0-9a-f]{64})$", text, re.MULTILINE).group(1)


def opened(client, why):
    for _ in range(60):
        try:
            if client.get("/privacy").status_code == 200:
                return client
        except httpx.TransportError:
            pass
        time.sleep(0.5)
    pytest.fail("Caddy did not start: " + why())


@pytest.fixture(scope="module")
def own_caddy(tmp_path_factory):
    """The same file in a Caddy on this machine: only the addresses behind it, the port and the log differ."""
    here, caddy = tmp_path_factory.mktemp("caddy"), os.environ["CADDY_BIN"]
    ports = []
    for _ in range(2):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            ports.append(s.getsockname()[1])
    door, behind = ports
    text = CADDYFILE.read_text(encoding="utf-8").replace("/data/access.log", (here / "access.log").as_posix())
    text, changed = re.subn(r"(app|hub|\{args\[0\]\}):8000", f"127.0.0.1:{behind}", text)
    assert changed == 4
    (here / "Caddyfile").write_text("{\n\tadmin off\n}\n" + text, encoding="utf-8")
    hashed = subprocess.run([caddy, "hash-password", "--plaintext", "password"], check=True, capture_output=True, text=True).stdout.strip()
    env = {**os.environ, "DOMAIN": f"http://localhost:{door}", "BASIC_AUTH_USER": "mia", "BASIC_AUTH_HASH": hashed,
           **{f"FRONT_DOOR_SECRET_{name.upper()}": secret for name, secret in SECRETS.items()}}
    config = ["--config", str(here / "Caddyfile"), "--adapter", "caddyfile"]
    up = subprocess.Popen([sys.executable, "-I", "-c", UPSTREAM.replace("PORT", str(behind)).replace("0.0.0.0", "127.0.0.1")])
    with (here / "out.txt").open("wb") as out:
        running = subprocess.Popen([caddy, "run", *config], env=env, stdout=out, stderr=out)
    try:
        with httpx.Client(base_url=f"http://localhost:{door}", timeout=120) as client:
            client.validate = lambda: subprocess.run([caddy, "validate", *config], env=env, check=True, capture_output=True)
            client.log = lambda: (here / "access.log").read_text(encoding="utf-8")
            yield opened(client, lambda: (here / "out.txt").read_text(encoding="utf-8"))
    finally:
        for process in (running, up):
            process.kill()
            process.wait()


@pytest.fixture(scope="module")
def front_door(request):
    if os.environ.get("CADDY_BIN"):
        yield request.getfixturevalue("own_caddy")
        return
    need_docker()
    tag = f"front-door-{uuid.uuid4().hex[:8]}"
    hashed = docker("run", "--rm", caddy_image(), "caddy", "hash-password", "--plaintext", "password")
    env = ["-e", "DOMAIN=http://localhost", "-e", "BASIC_AUTH_USER=mia", "-e", f"BASIC_AUTH_HASH={hashed}",
           *(a for name, secret in SECRETS.items() for a in ("-e", f"FRONT_DOOR_SECRET_{name.upper()}={secret}"))]
    docker("network", "create", tag)
    try:
        aliases = [a for name in ("app", "hub", "social", "growth") for a in ("--network-alias", name)]
        docker("run", "-d", "--name", f"{tag}-up", "--network", tag, *aliases, python_image(), "python", "-c",
               UPSTREAM.replace("PORT", "8000"))
        docker("create", "--name", f"{tag}-caddy", "--network", tag, "-p", "127.0.0.1::80", *env, caddy_image())
        docker("cp", str(CADDYFILE), f"{tag}-caddy:/etc/caddy/Caddyfile")
        docker("start", f"{tag}-caddy")
        port = docker("port", f"{tag}-caddy", "80/tcp").splitlines()[0].rsplit(":", 1)[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", headers={"Host": "localhost"}, timeout=120) as client:
            caddy = f"{tag}-caddy"
            client.validate = lambda: docker("exec", caddy, "caddy", "validate", "--config", "/etc/caddy/Caddyfile", "--adapter", "caddyfile")
            client.log = lambda: docker("exec", caddy, "cat", "/data/access.log")
            yield opened(client, lambda: docker("logs", caddy))
    finally:
        for name in (f"{tag}-caddy", f"{tag}-up"):
            subprocess.run(["docker", "rm", "-f", name], check=False, capture_output=True)
        subprocess.run(["docker", "network", "rm", tag], check=False, capture_output=True)


ME = ("mia", "password")


def test_caddy_accepts_the_file(front_door):
    front_door.validate()


@pytest.mark.parametrize("service", ["hub", "social", "growth"])
def test_a_faked_name_is_replaced(front_door, service):
    forged = {"X-Forwarded-User": "the-owner", "X-Front-Door": "guessed"}
    assert front_door.get(f"/{service}/ui/", headers=forged).status_code == 401
    seen = front_door.get(f"/{service}/ui/", headers=forged, auth=ME).json()
    assert seen["path"] == f"/{service}/ui/"
    assert seen["headers"]["x-forwarded-user"] == "mia" and seen["headers"]["x-front-door"] == SECRETS[service]
    assert "authorization" not in seen["headers"]


def test_the_editor_gets_no_name_and_never_the_secret(front_door):
    seen = front_door.get("/app", headers={"X-Forwarded-User": "the-owner", "X-Front-Door": SECRET}, auth=ME).json()
    assert "x-forwarded-user" not in seen["headers"] and "x-front-door" not in seen["headers"]


def test_the_open_paths_and_no_others(front_door):
    seen = front_door.get("/hub/healthz", headers={"X-Forwarded-User": "the-owner"}).json()
    assert "x-forwarded-user" not in seen["headers"] and "x-front-door" not in seen["headers"]
    assert refused(front_door, "/hub/healthz", b"x" * 2_000_000)  # anybody can reach it
    seen = front_door.post("/zoom/webhook", content=b"{}", headers={"X-Forwarded-User": "the-owner", "X-Front-Door": SECRET})
    assert "x-forwarded-user" not in seen.json()["headers"] and "x-front-door" not in seen.json()["headers"]
    for path in ("/privacy", "/zoom/webhook", "/api/v1/meetings"):
        assert front_door.get(path).status_code == 200, path
    for path in ("/", "/app", "/jobs", "/hub/", "/hub/healthz/x", "/hub/healthz/../ui/", "/social/healthz"):
        assert front_door.get(path).status_code == 401, path
    assert front_door.get("/buddy/healthz", auth=ME).status_code == 404


@pytest.mark.parametrize("service", ["hub", "social", "growth"])
def test_a_missing_last_slash_is_put_right(front_door, service):
    answer = front_door.get(f"/{service}", auth=ME)
    assert answer.status_code == 308 and answer.headers["location"] == f"/{service}/"


def refused(client, path: str, content, **more) -> bool:
    """An error, or the connection closed in the middle of the body."""
    try:
        return client.post(path, content=content, **more).status_code in (413, 502)
    except httpx.TransportError:
        return True


def test_2_mb_to_the_hub_is_refused(front_door):
    assert refused(front_door, "/hub/x", b"x" * 2_000_000, auth=ME)
    assert front_door.post("/hub/x", content=b"x" * 900_000, auth=ME).json()["bytes"] == 900_000

    def unannounced():  # chunked: no length is given beforehand
        for _ in range(20):
            yield b"x" * 100_000

    assert refused(front_door, "/hub/x", unannounced(), auth=ME)


def test_500_mb_to_the_editor_passes(front_door):
    def video():
        for _ in range(500):
            yield b"\0" * 1_000_000

    answer = front_door.post("/jobs", content=video(), headers={"Content-Length": "500000000"}, auth=ME)
    assert answer.status_code == 200 and answer.json()["bytes"] == 500_000_000


def test_zoom_may_send_only_a_little(front_door):
    assert front_door.post("/zoom/webhook", content=b"x" * 1000).json()["bytes"] == 1000
    assert refused(front_door, "/zoom/webhook", b"x" * 300_000)


def test_every_answer_has_the_frame_and_permission_headers(front_door):
    headers = front_door.get("/app", auth=ME).headers
    assert headers["x-frame-options"] == "SAMEORIGIN" and "frame-ancestors 'self'" in headers["content-security-policy"]
    assert "camera=()" in headers["permissions-policy"] and "server" not in headers


def test_the_access_log_keeps_no_codes_and_no_keys(front_door):
    front_door.get("/youtube/callback?code=SECRETCODE&state=SECRETSTATE&access_token=SECRETTOKEN&scope=shown",
                   headers={"X-API-Key": "SECRETKEY", "Referer": "https://example.com/?code=SECRETREF"}, auth=ME)
    time.sleep(1)
    log = front_door.log()
    lines = [json.loads(line) for line in log.splitlines()]
    assert any(line["request"]["uri"].startswith("/youtube/callback") and "scope=shown" in line["request"]["uri"]
               for line in lines)
    assert "SECRET" not in log and not any(secret in log for secret in SECRETS.values())


# ------------------------------------------------------------------ read from the files, everywhere


def test_every_service_has_a_secret_of_its_own():
    """One value for all would let each of them be any signed-in person at the others."""
    text = CADDYFILE.read_text(encoding="utf-8")
    names = {name: f"FRONT_DOOR_SECRET_{name.upper()}" for name in SECRETS}
    assert dict(re.findall(r'import service (\w+) "\{\$(\w+)\}"', text)) == names
    assert text.count("{$FRONT_DOOR_SECRET") == 3
    example = (ROOT / "deploy" / "caddy.env.example").read_text(encoding="utf-8")
    assert re.findall(r"^(FRONT_DOOR\w+)=(.*)$", example, re.MULTILINE) == [(name, "") for name in names.values()]


def test_no_service_holds_up_the_front_door():
    import yaml

    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
    assert "depends_on" not in services["caddy"] and services["caddy"]["mem_limit"] == "128m"
    app = services["app"]
    assert app["oom_score_adj"] == 500 and app["cpu_shares"] == 512
    assert app["mem_limit"] == "${EDITOR_MEM_LIMIT:-0}" and app["memswap_limit"] == "${EDITOR_MEMSWAP_LIMIT:-0}"
    assert all(s["logging"]["options"] == {"max-size": "20m", "max-file": "5"} for s in services.values())


def test_images_and_actions_are_named_by_exact_version():
    assert caddy_image() and python_image()
    for workflow in (ROOT / ".github" / "workflows").glob("*.yml"):
        for used in re.findall(r"uses: (\S+)", workflow.read_text(encoding="utf-8")):
            assert re.search(r"@[0-9a-f]{40}$", used), f"{workflow.name}: {used}"


# ------------------------------------------------------------------ an update, with real containers


COMPOSE = """
services:
  app:
    build: .
    image: highlight-cutter:latest
    networks: [default, flobrain]
  caddy:
    image: {caddy}
    volumes: ["./deploy/Caddyfile:/etc/caddy/Caddyfile:ro"]
    networks: [default, flobrain]
networks:
  flobrain: {{external: true}}
"""
RELEASE = """FROM {python}
LABEL com.flolabs.highlight-cutter="true"
HEALTHCHECK --interval=1s --timeout=3s --retries=2 CMD python -c "import sys; sys.exit(0)"
CMD ["python", "-c", "{main}"]
"""


@pytest.mark.skipif(not os.environ.get("REQUIRE_DOCKER"), reason="it clears Docker's build cache: only in CI")
def test_an_image_that_cannot_start_goes_back(tmp_path):
    """deploy/auto-update.sh with real Docker: a good release, then one whose program ends at once."""
    need_docker()

    def dockerfile(main: str) -> str:
        return RELEASE.format(python=python_image(), main=main)

    def git(*args: str, where=tmp_path / "origin") -> str:
        return subprocess.run(["git", "-c", "user.name=T", "-c", "user.email=t@example.com", *args], cwd=where,
                              check=True, capture_output=True, text=True).stdout.strip()

    def update() -> subprocess.CompletedProcess:
        env = {**os.environ, "FLOBRAIN_STATE_DIR": str(tmp_path / "locks"), "FLOBRAIN_DIR": str(tmp_path / "none"),
               "HEALTH_TRIES": "20", "HEALTH_STEP_S": "1", "MIN_FREE_GB": "0"}
        return subprocess.run(["bash", "deploy/auto-update.sh"], check=False, cwd=tmp_path / "server", env=env,
                              capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600)

    def running() -> str:
        cid = subprocess.run(["docker", "compose", "ps", "-q", "app"], check=True, cwd=tmp_path / "server",
                             capture_output=True, text=True).stdout.strip()
        return docker("inspect", "--format", "{{.Image}} {{.State.Health.Status}}", cid)

    origin = tmp_path / "origin"
    origin.mkdir()
    (tmp_path / "locks").mkdir()
    git("init", "-q", "-b", "main")
    shutil.copytree(ROOT / "deploy", origin / "deploy")
    shutil.copyfile(ROOT / ".gitignore", origin / ".gitignore")
    (origin / "deploy" / "Caddyfile").write_text(":80 {\n\trespond 200\n}\n")
    (origin / "docker-compose.yml").write_text(COMPOSE.format(caddy=caddy_image()))
    (origin / "Dockerfile").write_text(dockerfile("import time; time.sleep(9999)"))
    git("add", "-A")
    git("commit", "-q", "-m", "one")
    git("clone", "-q", str(origin), str(tmp_path / "server"), where=tmp_path)
    try:
        first = update()
        assert first.returncode == 0, first.stdout + first.stderr
        image, good = running(), git("rev-parse", "HEAD")
        assert image.endswith(" healthy")

        (origin / "Dockerfile").write_text(dockerfile("raise SystemExit(1)"))
        git("commit", "-q", "-am", "two")
        started = time.monotonic()
        second = update()
        assert second.returncode == 1 and "Going back" in second.stdout, second.stdout + second.stderr
        assert time.monotonic() - started < 300
        assert running() == image
        assert git("rev-parse", "HEAD", where=tmp_path / "server") == good

        (origin / "Dockerfile").write_text(dockerfile("import time; time.sleep(9998)"))
        git("commit", "-q", "-am", "three")
        third = update()  # and the next good one goes live as if nothing had happened
        assert third.returncode == 0, third.stdout + third.stderr
        assert running() != image and running().endswith(" healthy")
    finally:
        subprocess.run(["docker", "compose", "down", "-v"], check=False, cwd=tmp_path / "server", capture_output=True)
