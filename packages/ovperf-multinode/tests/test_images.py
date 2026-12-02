# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import json
import re
import threading
import urllib.error
import urllib.parse

import pytest

from ovperf.multinode import images
from ovperf.multinode.config import ConfigError, Node, Role
from ovperf.remote import RemoteCommandResult

# Any publisher: this one tags builds build-<run>.<attempt>.
ACME = images.Publisher("acme", re.compile(r"build-[0-9]+\.[0-9]+\Z"), platform="linux/arm64")
SERVER, CLIENT = "registry.example/acme/server", "registry.example/acme/client"
OLD, NEW, NEWER = "build-100.1", "build-205.1", "build-300.1"


def acme(component, version=NEW):
    return images.Published(f"registry.example/acme/{component}", ACME, version)


def digest(repository, tag):
    return "sha256:" + format(abs(hash((repository, tag))), "x").rjust(64, "0")[-64:]


class FakeRegistry:
    def __init__(self, missing=()):
        self.missing, self.lookups = set(missing), []

    def digest(self, repository, tag, *, deadline=None):
        self.lookups.append((repository, tag))
        if (repository, tag) in self.missing:
            raise ConfigError(f"Registry has no {repository}:{tag} (HTTP 404)")
        return digest(repository, tag)


@pytest.fixture
def hosts(monkeypatch):
    """Docker on fake hosts: ``loaded`` images are present, anything else pulls."""
    state = {"loaded": set(), "calls": [], "closed": [], "fail_pull": None, "platform": ("linux", "arm64"),
             "wrong_digest": False, "timeouts": [], "unreachable": False}

    class Transport:
        def __init__(self, node):
            self.node = node

        def run(self, argv, *, timeout, input_text=None):
            state["calls"].append((self.node, tuple(argv)))
            reference = argv[-1]
            if state["unreachable"]:
                return RemoteCommandResult(tuple(argv), 255, 0, "", "ssh: connect timed out")
            if argv[1] == "pull":
                state["timeouts"].append(timeout)
                if state.get("on_pull"):
                    state["on_pull"](self.node)
                if state["fail_pull"] in (self.node, reference):
                    return RemoteCommandResult(tuple(argv), 1, 0, "", "denied")
                state["loaded"].add((self.node, reference))
                return RemoteCommandResult(tuple(argv), 0, 0, "", "")
            if (self.node, reference) not in state["loaded"]:
                return RemoteCommandResult(tuple(argv), 1, 0, "", "No such image")
            if argv[4] == '{"id":{{json .Id}}}':
                return RemoteCommandResult(tuple(argv), 0, 0, json.dumps({"id": "sha256:" + "f" * 64}), "")
            os_, architecture = state["platform"]
            return RemoteCommandResult(tuple(argv), 0, 0, json.dumps({
                "id": "sha256:" + "f" * 64, "digests": [] if state["wrong_digest"] else [reference],
                "architecture": architecture, "os": os_}), "")

        def close(self):
            state["closed"].append(self.node)

    monkeypatch.setattr(Node, "make_transport", lambda self: Transport(self.host))
    nodes = {alias: Node("ssh", host=alias, user="benchmark") for alias in ("node-a", "node-b")}
    return nodes, state


def pulls(state):
    return [(node, argv[-1]) for node, argv in state["calls"] if argv[1] == "pull"]


def test_a_published_build_resolves_to_its_digest_and_an_exact_image_passes_through():
    registry = FakeRegistry()
    exact = "registry.example/app@sha256:" + "1" * 64
    resolved = images.resolve({"node-a": acme("server", OLD), "app": exact}, registry)
    assert resolved["node-a"] == images.Resolved(f"{SERVER}@{digest(SERVER, OLD)}", "recipe", f"{SERVER}:{OLD}", "linux/arm64")
    assert registry.lookups == [(SERVER, OLD)] and resolved["app"] == images.Resolved(exact, "config", exact)


def test_exact_images_never_contact_a_registry(monkeypatch):
    monkeypatch.setattr(images, "Registry", lambda: pytest.fail("no registry needed"))
    assert images.resolve({"app": "sha256:" + "1" * 64})["app"].source == "config"


@pytest.mark.parametrize("version", ["latest", "main", "build-1", "build-x.1", ""])
def test_a_version_is_one_build_tag(version):
    with pytest.raises(ValueError):
        acme("server", version)


def test_a_role_takes_the_run_image_else_the_recipe_source():
    source = acme("server")
    exact = "sha256:" + "2" * 64
    assert images.role_image({"node": "n"}, "node-a", source) is source
    assert images.role_image({"node": "n", "image": exact}, "node-a", source) == exact
    with pytest.raises(ConfigError, match="requires an image"):
        images.role_image({"node": "n"}, "app", None)
    with pytest.raises(ConfigError, match="immutable"):
        images.role_image({"node": "n", "image": f"{SERVER}:latest"}, "node-a", source)


def test_each_host_pulls_each_image_once_and_keeps_what_it_has(hosts):
    nodes, state = hosts
    present = "registry.example/app@sha256:" + "3" * 64
    state["loaded"].add(("node-b", present))
    server_image, client_image = f"{SERVER}@sha256:" + "4" * 64, f"{CLIENT}@sha256:" + "5" * 64
    evidence = images.provision(nodes, {"node-a": {server_image: "linux/arm64"},
                                        "node-b": {client_image: "linux/arm64", present: None}})
    assert sorted(pulls(state)) == [("node-a", server_image), ("node-b", client_image)]
    assert evidence["node-b"][present]["pulled"] is False and evidence["node-b"][client_image]["pulled"] is True
    assert evidence["node-a"][server_image]["image_id"] == "sha256:" + "f" * 64
    assert sorted(state["closed"]) == ["node-a", "node-b"]


def test_a_missing_local_image_id_fails_without_a_pull(hosts):
    nodes, state = hosts
    with pytest.raises(images.PreparationFailed, match="not loaded and cannot be pulled"):
        images.provision(nodes, {"node-a": {"sha256:" + "6" * 64: None}})
    assert pulls(state) == [] and state["closed"] == ["node-a"]


@pytest.mark.parametrize("fault, message", [
    ("fail_pull", "docker pull failed"),
    ("platform", "expected linux/arm64"),
    ("wrong_digest", "pin was not resolved"),
])
def test_a_failed_pull_or_verification_stops_preparation_and_closes_the_host(hosts, fault, message):
    nodes, state = hosts
    state.update(fail_pull="node-a") if fault == "fail_pull" else state.update(
        {"platform": ("linux", "amd64")} if fault == "platform" else {"wrong_digest": True})
    with pytest.raises(images.PreparationFailed, match=message):
        images.provision(nodes, {"node-a": {f"{SERVER}@sha256:" + "7" * 64: "linux/arm64"}})
    assert state["closed"] == ["node-a"]


def test_pulls_share_one_preparation_deadline(hosts):
    nodes, state = hosts
    images.provision(nodes, {"node-a": {f"{SERVER}@sha256:" + "8" * 64: None}}, timeout=7200)
    assert 600 < state["timeouts"][0] <= 7200  # Not capped below the requested deadline.
    for timeout in (0, 7201, float("nan")):
        with pytest.raises(ConfigError):
            images.provision(nodes, {}, timeout=timeout)


def test_prepare_returns_immutable_roles_and_records_where_each_image_came_from(hosts):
    nodes, state = hosts
    app = "registry.example/app@sha256:" + "9" * 64
    roles = {"worker-0": Role("node-a", acme("server")), "worker-1": Role("node-a", acme("server")),
             "frontend": Role("node-b", acme("client")), "app": Role("node-b", app)}
    registry = FakeRegistry()
    prepared, evidence = images.prepare(nodes, roles, registry=registry)
    assert sorted(registry.lookups) == [(CLIENT, NEW), (SERVER, NEW)]  # Once per repository and version.
    server_image = f"{SERVER}@{digest(SERVER, NEW)}"
    assert prepared["worker-0"].image == prepared["worker-1"].image == server_image
    assert prepared["app"] == roles["app"]
    assert pulls(state).count(("node-a", server_image)) == 1
    assert evidence["roles"]["frontend"] == {"source": "recipe", "requested": f"{CLIENT}:{NEW}",
                                             "reference": f"{CLIENT}@{digest(CLIENT, NEW)}"}
    assert evidence["roles"]["app"]["source"] == "config"
    assert set(evidence["hosts"]["node-b"]) == {f"{CLIENT}@{digest(CLIENT, NEW)}", app}


class Response(io.BytesIO):
    def __init__(self, body=b"", headers=None):
        super().__init__(body)
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_registry_answers_a_bearer_challenge_per_repository():
    requests, good = [], "sha256:" + "a" * 64

    def opener(request, timeout):
        requests.append((request.full_url, request.get_header("Authorization")))
        repository = "team/app" if "/team/app/" in request.full_url or "team%2Fapp" in request.full_url else "team/tool"
        if request.full_url.startswith("https://registry.example/token"):
            return Response(json.dumps({"token": "t0ken-" + repository}).encode())
        if request.get_header("Authorization") != "Bearer t0ken-" + repository:
            challenge = f'Bearer realm="https://registry.example/token",service="registry",scope="repository:{repository}:pull"'
            raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {"WWW-Authenticate": challenge}, None)
        return Response(headers={"Docker-Content-Digest": good})

    registry = images.Registry(username="user", token="secret", opener=opener)
    for repository in ("registry.example/team/app", "registry.example/team/tool", "registry.example/team/app"):
        assert registry.digest(repository, NEW) == good
    assert requests[0] == (f"https://registry.example/v2/team/app/manifests/{NEW}", "Basic dXNlcjpzZWNyZXQ=")
    assert requests[1][0].startswith("https://registry.example/token?") and "scope=repository%3Ateam%2Fapp%3Apull" in requests[1][0]
    # Each repository's token is kept for it: the third lookup needs no new challenge.
    assert len(requests) == 7 and requests[-1][1] == "Bearer t0ken-team/app"


def test_registry_reads_the_manifest_digest_and_rejects_a_missing_one():
    good = "sha256:" + "a" * 64
    registry = images.Registry(username="", token="", opener=lambda request, timeout: Response(
        headers={"Docker-Content-Digest": good if request.full_url.endswith(NEW) else ""}))
    assert registry.digest("registry.example/team/app", NEW) == good
    with pytest.raises(ConfigError, match="no manifest digest"):
        registry.digest("registry.example/team/app", OLD)


def test_registry_refuses_a_token_realm_that_is_not_https():
    def opener(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized",
                                     {"WWW-Authenticate": 'Bearer realm="http://evil.example/token"'}, None)

    with pytest.raises(ConfigError, match="HTTPS"):
        images.Registry(username="u", token="t", opener=opener).digest("registry.example/team/app", NEW)


def test_each_image_is_checked_for_its_own_publishers_platform():
    other = images.Publisher("other", ACME.pattern)
    resolved = images.resolve({"p": acme("server", NEWER), "r": images.Published(CLIENT, other, OLD)}, FakeRegistry())
    assert resolved["p"].requested.endswith(NEWER) and resolved["r"].requested.endswith(OLD)
    assert resolved["p"].platform == "linux/arm64" and resolved["r"].platform is None


def test_each_node_is_provisioned_by_the_backend_of_its_transport(hosts, monkeypatch):
    nodes, state = hosts
    seen = []

    class Cluster:
        def provision(self, nodes, wanted, remaining, *, owner=None):
            seen.append((sorted(wanted), remaining() > 0))
            return {alias: {ref: {"image_id": "verified"} for ref in refs} for alias, refs in wanted.items()}

    monkeypatch.setitem(images.PROVISIONERS, "kubernetes", Cluster())
    nodes = {**nodes, "pods": Node("kubernetes")}
    image = f"{SERVER}@sha256:" + "a" * 64
    evidence = images.provision(nodes, {"node-a": {image: None}, "pods": {image: None}})
    assert seen == [(["pods"], True)] and pulls(state) == [("node-a", image)]
    assert evidence["pods"][image] == {"image_id": "verified"} and evidence["node-a"][image]["pulled"] is True
    monkeypatch.delitem(images.PROVISIONERS, "kubernetes")
    with pytest.raises(ConfigError, match="No image provisioner for kubernetes nodes"):
        images.provision(nodes, {"pods": {image: None}})


def test_hosts_are_prepared_at_the_same_time(hosts):
    nodes, state = hosts
    both = threading.Barrier(2, timeout=10)  # Only passes if both hosts pull at once.
    state["on_pull"] = lambda node: both.wait()
    images.provision(nodes, {"node-a": {f"{SERVER}@sha256:" + "b" * 64: None},
                             "node-b": {f"{CLIENT}@sha256:" + "c" * 64: None}})
    assert sorted(node for node, _ in pulls(state)) == ["node-a", "node-b"]


def test_one_failed_host_stops_the_others_and_reports_its_own_error(hosts):
    nodes, state = hosts
    started, released = threading.Event(), threading.Event()

    def on_pull(node):
        if node == "node-b":  # Still pulling when node-a fails; must not start its next image.
            started.set()
            released.wait(10)
        else:
            started.wait(10)  # node-a fails only once node-b is mid-pull.

    state.update(fail_pull="node-a", on_pull=on_pull)
    timer = threading.Timer(.2, released.set)
    timer.start()
    with pytest.raises(images.PreparationFailed, match="node-a: docker pull failed") as failure:
        images.provision(nodes, {"node-a": {f"{SERVER}@sha256:" + "d" * 64: None},
                                 "node-b": {f"{CLIENT}@sha256:" + "e" * 64: None, f"{CLIENT}@sha256:" + "f" * 64: None}})
    timer.cancel()
    assert sorted(state["closed"]) == ["node-a", "node-b"]
    assert [node for node, _ in pulls(state)].count("node-b") == 1
    # node-b's pull finished but it stopped before verifying it, so nothing is claimed.
    assert failure.value.evidence == {"node-a": {}, "node-b": {}}


def test_an_unreachable_host_is_not_mistaken_for_a_missing_image(hosts):
    nodes, state = hosts
    state["unreachable"] = True
    with pytest.raises(images.PreparationFailed, match="node-a: could not check"):
        images.provision(nodes, {"node-a": {f"{SERVER}@sha256:" + "3" * 64: None}})
    assert pulls(state) == []


def test_a_failure_keeps_what_was_resolved_and_pulled(hosts):
    nodes, state = hosts
    first, second = f"{SERVER}@sha256:" + "4" * 64, f"{SERVER}@sha256:" + "5" * 64
    state["fail_pull"] = second
    roles = {"a": Role("node-a", first), "b": Role("node-a", second)}
    with pytest.raises(images.PreparationFailed, match="docker pull failed") as failure:
        images.prepare(nodes, roles, registry=FakeRegistry())
    evidence = failure.value.evidence
    assert set(evidence["roles"]) == {"a", "b"} and list(evidence["hosts"]["node-a"]) == [first]
    assert pulls(state) == [("node-a", first), ("node-a", second)]


def test_a_failed_resolution_keeps_the_roles_resolved_before_it(hosts):
    nodes, state = hosts
    roles = {"a": Role("node-a", acme("server")), "b": Role("node-a", acme("client")),
             "c": Role("node-a", f"{SERVER}@sha256:" + "4" * 64)}
    with pytest.raises(images.PreparationFailed, match="Image resolution failed: Registry has no") as failure:
        images.prepare(nodes, roles, registry=FakeRegistry({(CLIENT, NEW)}))
    assert failure.value.evidence == {"hosts": {}, "roles": {
        "a": {"source": "recipe", "requested": f"{SERVER}:{NEW}", "reference": f"{SERVER}@{digest(SERVER, NEW)}"},
        "b": {"source": "recipe", "requested": f"{CLIENT}:{NEW}"},
        "c": {"source": "config", "requested": f"{SERVER}@sha256:" + "4" * 64}}}
    assert pulls(state) == []


def test_roles_sharing_an_image_keep_its_platform_check(hosts, monkeypatch):
    nodes, _ = hosts
    published = f"{SERVER}@{digest(SERVER, NEW)}"
    wanted = []
    monkeypatch.setattr(images, "provision", lambda nodes, requested, **kwargs: wanted.append(requested) or {})
    images.prepare(nodes, {"a": Role("node-a", acme("server")), "b": Role("node-a", published)}, registry=FakeRegistry())
    assert wanted == [{"node-a": {published: "linux/arm64"}}]
    other = images.Published(SERVER, images.Publisher("other", ACME.pattern, platform="linux/amd64"), NEW)
    with pytest.raises(images.PreparationFailed, match="both linux/arm64 and linux/amd64"):
        images.prepare(nodes, {"a": Role("node-a", acme("server")), "b": Role("node-a", other)}, registry=FakeRegistry())


def test_registry_sends_basic_credentials_only_when_set():
    seen = []

    def opener(request, timeout):
        seen.append(request.get_header("Authorization"))
        return Response(headers={"Docker-Content-Digest": "sha256:" + "a" * 64})

    images.Registry(username="user", token="secret", opener=opener).digest("registry.example/team/app", OLD)
    images.Registry(username="", token="", opener=opener).digest("registry.example/team/app", OLD)
    assert seen == ["Basic dXNlcjpzZWNyZXQ=", None]


@pytest.mark.parametrize("auth_hosts", [None, ["registry.example"]])
def test_registry_credentials_go_only_to_the_registry_they_belong_to(auth_hosts):
    seen = []

    def opener(request, timeout):
        seen.append((urllib.parse.urlsplit(request.full_url).netloc, request.get_header("Authorization")))
        return Response(headers={"Docker-Content-Digest": "sha256:" + "a" * 64})

    registry = images.Registry(username="user", token="secret", opener=opener, auth_hosts=auth_hosts)
    for repository in ("registry.example/team/app", "public.example/team/tool", "registry.example/team/other"):
        registry.digest(repository, OLD)
    # Unset, the first registry the run uses owns the login; another registry is asked anonymously.
    assert seen == [("registry.example", "Basic dXNlcjpzZWNyZXQ="), ("public.example", None),
                    ("registry.example", "Basic dXNlcjpzZWNyZXQ=")]


def test_registry_credentials_follow_the_listed_hosts_and_reject_malformed_ones():
    seen = []

    def opener(request, timeout):
        seen.append(request.get_header("Authorization"))
        return Response(headers={"Docker-Content-Digest": "sha256:" + "a" * 64})

    registry = images.Registry(username="user", token="secret", opener=opener, auth_hosts=["mirror.example:5000"])
    registry.digest("registry.example/team/app", OLD)
    registry.digest("mirror.example:5000/team/app", OLD)
    assert seen == [None, "Basic dXNlcjpzZWNyZXQ="]
    with pytest.raises(ConfigError, match="host or host:port"):
        images.Registry(username="user", token="secret", opener=opener, auth_hosts=["https://registry.example/v2"])


def recording_opener(seen):
    def opener(request, timeout):
        seen.append((urllib.parse.urlsplit(request.full_url).netloc, request.get_header("Authorization")))
        return Response(headers={"Docker-Content-Digest": "sha256:" + "a" * 64})
    return opener


def test_unbound_credentials_are_refused_for_images_from_several_registries_before_any_request(monkeypatch):
    monkeypatch.delenv("OVPERF_REGISTRY_AUTH_HOSTS", raising=False)
    seen = []
    roles = {"public": images.Published("public.example/team/tool", ACME, NEW),
             "private": images.Published("private.example/team/app", ACME, NEW)}
    with pytest.raises(ConfigError, match=r"2 registries \(private.example, public.example\): set OVPERF_REGISTRY_AUTH_HOSTS"):
        images.resolve(roles, images.Registry(username="user", token="secret", opener=recording_opener(seen)))
    assert seen == []
    # Named, the login goes to its registry only and the public one is asked anonymously.
    images.resolve(roles, images.Registry(username="user", token="secret", opener=recording_opener(seen),
                                          auth_hosts=["private.example"]))
    assert seen == [("public.example", None), ("private.example", "Basic dXNlcjpzZWNyZXQ=")]


def test_a_single_registry_run_keeps_unbound_credentials(monkeypatch):
    monkeypatch.delenv("OVPERF_REGISTRY_AUTH_HOSTS", raising=False)
    seen = []
    roles = {"a": images.Published("private.example/team/app", ACME, NEW),
             "b": images.Published("private.example/team/tool", ACME, NEW)}
    images.resolve(roles, images.Registry(username="user", token="secret", opener=recording_opener(seen)))
    assert seen == [("private.example", "Basic dXNlcjpzZWNyZXQ=")] * 2


@pytest.mark.parametrize("source", ["argument", "environment"])
def test_an_empty_auth_host_list_sends_the_credentials_nowhere(monkeypatch, source):
    seen = []
    if source == "environment":
        monkeypatch.setenv("OVPERF_REGISTRY_AUTH_HOSTS", "")
        registry = images.Registry(username="user", token="secret", opener=recording_opener(seen))
    else:
        monkeypatch.delenv("OVPERF_REGISTRY_AUTH_HOSTS", raising=False)
        registry = images.Registry(username="user", token="secret", opener=recording_opener(seen), auth_hosts=[])
    registry.digest("private.example/team/app", OLD)
    assert seen == [("private.example", None)]


def test_registry_never_follows_redirects():
    assert images._NoRedirect().redirect_request(None, None, 302, "Found", {}, "https://other.example/") is None


def test_registry_errors_name_the_image():
    def missing(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)

    def offline(request, timeout):
        raise urllib.error.URLError("connection refused")

    def refused(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", {}, None)

    with pytest.raises(ConfigError, match=f"Registry has no registry.example/team/app:{NEW} .HTTP 404."):
        images.Registry(username="", token="", opener=missing).digest("registry.example/team/app", NEW)
    # Refused access is not a missing build: it names the credentials the run needs.
    with pytest.raises(ConfigError, match=f"refused registry.example/team/app:{NEW} .HTTP 403.: .*OVPERF_REGISTRY_TOKEN"):
        images.Registry(username="", token="", opener=refused).digest("registry.example/team/app", NEW)
    with pytest.raises(ConfigError, match=f"could not read registry.example/team/app:{NEW}: .*connection refused"):
        images.Registry(username="", token="", opener=offline).digest("registry.example/team/app", NEW)


@pytest.mark.parametrize('realm,allowed', [
    ('https://unrelated.example/token', False),
    ('https://auth.example:444/token', False),
    ('https://user@auth.example/token', False),
    ('https://auth.example/token', True),
])
def test_registry_only_sends_credentials_to_trusted_token_services(realm, allowed):
    requests = []
    def opener(request, timeout):
        requests.append(request)
        if request.full_url.startswith(realm):
            return Response(b'{"token": "accepted"}')
        if request.get_header('Authorization') != 'Bearer accepted':
            raise urllib.error.HTTPError(request.full_url, 401, 'Unauthorized',
                                         {'WWW-Authenticate': f'Bearer realm="{realm}"'}, None)
        return Response(headers={'Docker-Content-Digest': 'sha256:' + 'a' * 64})
    registry = images.Registry(username='user', token='secret', opener=opener,
                               auth_origins=['https://auth.example'])
    if allowed:
        assert registry.digest(SERVER, NEW) == 'sha256:' + 'a' * 64
        assert requests[1].get_header('Authorization') == 'Basic dXNlcjpzZWNyZXQ='
    else:
        with pytest.raises(ConfigError, match='token realm'):
            registry.digest(SERVER, NEW)
        assert len(requests) == 1  # No request, authenticated or otherwise, to the rejected realm.


def test_resolution_shares_one_deadline_across_repositories_and_manifests(monkeypatch):
    now, calls = [0.0], []
    monkeypatch.setattr(images.time, 'monotonic', lambda: now[0])
    def opener(request, timeout):
        calls.append((request.method, timeout))
        now[0] += 2
        return Response(headers={'Docker-Content-Digest': 'sha256:' + 'a' * 64})
    registry = images.Registry(username='', token='', opener=opener)
    with pytest.raises(ConfigError, match='deadline exceeded'):
        images.resolve({'a': acme('server'), 'b': acme('client'), 'c': acme('other')}, registry, timeout=5)
    assert calls == [('HEAD', 5), ('HEAD', 3), ('HEAD', 1)]


@pytest.fixture(params=["http", "https"])
def trickling_registry(request, tmp_path, monkeypatch):
    """A registry on loopback, over plain HTTP or TLS, that sends its response a byte every
    50 ms: the headers when ``trickle`` is "headers", else the body. A complete response
    takes over 1.5 seconds."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import shutil
    import ssl
    import subprocess
    import time

    trickle = {"part": "body"}

    class Trickling(BaseHTTPRequestHandler):
        def respond(self, body):
            def send(data):
                for byte in data:
                    self.wfile.write(bytes([byte]))
                    self.wfile.flush()
                    time.sleep(.05)
            head = (b"HTTP/1.1 200 OK\r\nDocker-Content-Digest: sha256:" + b"a" * 64
                    + b"\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n")
            try:
                if trickle["part"] == "headers":
                    send(head)
                else:
                    self.wfile.write(head)
                    send(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            self.respond(b'{"token": "accepted"}')

        def do_HEAD(self):
            self.respond(b"")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Trickling)
    if request.param == "https":
        if not shutil.which("openssl"):
            server.server_close()
            pytest.skip("openssl is needed for a test certificate")
        key, cert = tmp_path / "key.pem", tmp_path / "cert.pem"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-keyout", str(key),
                        "-out", str(cert), "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1"],
                       check=True, capture_output=True)
        monkeypatch.setenv("SSL_CERT_FILE", str(cert))  # The client trusts it through its default context.
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key)
        server.socket = context.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"{request.param}://127.0.0.1:{server.server_port}/", trickle
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_a_manifest_lookup_whose_headers_trickle_stops_at_the_deadline(trickling_registry, monkeypatch):
    import time
    url, trickle = trickling_registry
    trickle["part"] = "headers"
    # The real opener, pointed at the loopback registry: its connections are watched.
    monkeypatch.setattr(images.Registry, "_base", staticmethod(lambda repository: url.rstrip("/")))
    started = time.monotonic()
    with pytest.raises(ConfigError, match="deadline exceeded"):
        images.Registry(username="", token="").digest(SERVER, NEW, deadline=started + .2)
    assert time.monotonic() - started < .7


@pytest.mark.parametrize("part", ["headers", "body"])
def test_a_token_whose_response_trickles_stops_at_the_deadline(trickling_registry, part):
    import time
    import urllib.request
    url, trickle = trickling_registry
    trickle["part"] = part
    registry = images.Registry(username="", token="")
    real = registry.open
    # The realm must be HTTPS; the token request goes to the loopback registry instead.
    registry.open = lambda request, timeout: real(urllib.request.Request(url), timeout=timeout)
    started = time.monotonic()
    with pytest.raises(ConfigError, match="deadline exceeded"):
        registry._token('Bearer realm="https://registry.example/token"', "https://registry.example", started + .2)
    assert time.monotonic() - started < .7


def test_a_failed_host_release_keeps_what_each_host_verified(hosts):
    from contextlib import contextmanager
    nodes, state = hosts
    image = f"{SERVER}@sha256:" + "6" * 64

    @contextmanager
    def ownership():
        yield None
        raise RuntimeError("Attempt failed during evidence collection or shutdown")

    with pytest.raises(images.PreparationFailed, match="evidence collection or shutdown") as failure:
        images.prepare(nodes, {"a": Role("node-a", image)}, ownership=ownership())
    assert failure.value.evidence["hosts"]["node-a"][image]["pulled"] is True


def test_any_failure_to_claim_hosts_is_a_preparation_failure_with_its_evidence(hosts):
    from contextlib import contextmanager
    nodes, _ = hosts

    @contextmanager
    def ownership():
        raise FileExistsError("image-preparation-session")
        yield

    image = f"{SERVER}@sha256:" + "7" * 64
    with pytest.raises(images.PreparationFailed, match="image-preparation-session") as failure:
        images.prepare(nodes, {"a": Role("node-a", image)}, ownership=ownership())
    assert failure.value.evidence == {"roles": {"a": {"source": "config", "requested": image, "reference": image}}, "hosts": {}}


def _pull_owner(*, interrupt=None):
    from types import SimpleNamespace
    started, checks = [], []

    def check():
        checks.append(True)
        if interrupt is not None and len(checks) > 1:
            raise interrupt

    owner = SimpleNamespace(
        agents={"node": SimpleNamespace(transport=SimpleNamespace(), python="python3",
                                        read=lambda name, **kw: "pulled" if name.endswith("stdout.log") else "")},
        start=lambda host, name, launch: started.append(launch.argv), check=check, remaining=lambda: 5,
        process_status=lambda host, name: {"returncode": None if interrupt is not None else 0},
        cancelled=threading.Event())
    return owner, started


def test_an_interrupted_authenticated_pull_raises_its_cause_and_leaves_cleanup_unconfirmed(monkeypatch):
    from ovperf.multinode import coordination
    monkeypatch.setattr(coordination, "_docker_auth_source", lambda *a, **kw: "print('helper')")
    owner, started = _pull_owner(interrupt=coordination.Cancelled("run cancelled"))
    owner.cancelled.wait = lambda timeout: None
    with pytest.raises(coordination.Cancelled, match="run cancelled"):
        coordination.RunSession.pull_image(owner, "node", f"{SERVER}@sha256:" + "a" * 64, timeout=5)
    assert started == [("python3", "-I", "-c", "print('helper')")]
    # The helper may not have removed its private credentials: later authenticated Docker calls are refused.
    assert owner.agents["node"].transport._docker_cleanup_unconfirmed is True


def test_an_unauthenticated_pull_runs_under_the_supervisor(monkeypatch):
    from ovperf.multinode import coordination
    monkeypatch.setattr(coordination, "_docker_auth_source", lambda *a, **kw: None)
    owner, started = _pull_owner()
    reference = f"{SERVER}@sha256:" + "a" * 64
    result = coordination.RunSession.pull_image(owner, "node", reference, timeout=5)
    assert started == [("docker", "pull", reference)] and result.returncode == 0 and result.stdout == "pulled"


def test_a_supervised_pull_runs_under_the_transports_docker_group(monkeypatch):
    from ovperf.multinode import coordination
    monkeypatch.setattr(coordination, "_docker_auth_source", lambda *a, **kw: None)
    owner, started = _pull_owner()
    owner.agents["node"].transport.docker_group = True
    reference = f"{SERVER}@sha256:" + "a" * 64
    coordination.RunSession.pull_image(owner, "node", reference, timeout=5)
    assert started == [("sg", "docker", "-c", f"exec docker pull {reference}")]
