# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Container images of multi-node recipes: where each comes from, and placing it on the hosts.

A recipe names each role's image source in its ``IMAGES``; a run configuration may give a
role an exact image instead, for that run only. Before any attempt, :func:`prepare` resolves
every source to an immutable reference without contacting a host, then makes each image
present on the nodes that run it. Attempts never pull: their preflight only verifies what
preparation left on the host, and launches use ``--pull=never``.

Nothing here knows a particular publisher: a publisher describes itself (:class:`Publisher`:
its name, how it tags builds, its platform), and recipes name one build of its images with
:class:`Published`.

Resolution is the same for every execution backend; provisioning is per backend
(:data:`PROVISIONERS`, chosen by each node's transport). Docker hosts, local or over SSH,
are the only one today. A Kubernetes backend would add its provisioner and change nothing
above it: the resolved digest goes into the pod spec, the kubelet pulls it with the
cluster's image pull secrets, and the provisioner verifies each pod's reported image ID.
"""
from __future__ import annotations

import base64
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import http.client
import json
import os
import re
import socket
import threading
import time
from typing import Callable, Pattern, Protocol
import urllib.error
import urllib.parse
import urllib.request

from .config import _IMAGE, ConfigError

_REPOSITORY = re.compile(r"[a-z0-9][a-z0-9._-]*(?::[0-9]{1,5})?(?:/[a-z0-9][a-z0-9._-]*)+\Z")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}\Z")
_MANIFESTS = ", ".join(("application/vnd.oci.image.index.v1+json", "application/vnd.oci.image.manifest.v1+json",
                        "application/vnd.docker.distribution.manifest.list.v2+json",
                        "application/vnd.docker.distribution.manifest.v2+json"))


@dataclass(frozen=True)
class Publisher:
    """Who builds a set of images and how it tags each build.

    ``pattern`` matches a build tag. ``platform`` (``os/architecture``), when given, is
    checked on every host.
    """
    name: str
    pattern: Pattern
    platform: str | None = None


@dataclass(frozen=True)
class Published:
    """One build of an image ``publisher`` pushes as ``<repository>:<build tag>``.

    The run uses, and its report records, the immutable digest the tag resolves to.
    """
    repository: str
    publisher: Publisher
    version: str

    def __post_init__(self):
        if not isinstance(self.repository, str) or not _REPOSITORY.fullmatch(self.repository):
            raise ValueError(f"Invalid image repository: {self.repository!r}")
        if not isinstance(self.version, str) or not self.publisher.pattern.fullmatch(self.version):
            raise ValueError(f"A {self.publisher.name} version is one build tag: {self.version!r}")

    def __str__(self):
        return f"{self.repository}:{self.version}"


def role_image(value: dict, name: str, default: Published | None):
    """A role's image: the run configuration's exact ``image`` when it gives one, else the
    recipe's published source."""
    if "image" not in value:
        if default is None:
            raise ConfigError(f"{name} requires an image")
        return default
    if not isinstance(value["image"], str) or not _IMAGE.fullmatch(value["image"]):
        raise ConfigError(f"{name} requires an immutable image ID or digest reference")
    return value["image"]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # Never forward credentials to another host.


def _shutdown(sock):
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass  # Already closed.


class _Deadline:
    """The total deadline of one registry exchange: connection, response headers and body.

    urllib's timeout bounds each socket wait, not a server that keeps trickling bytes. The
    connections the exchange opens (:class:`_DeadlineHandler`) are shut down when the
    deadline passes, which interrupts whatever read is in progress. Each is watched through
    a duplicate of its socket: TLS takes the socket it wraps over, and a shutdown applies to
    the connection whichever descriptor it goes through.
    """
    _current = threading.local()

    def __init__(self, deadline: float):
        self.sockets, self.expired, self.lock = [], False, threading.Lock()
        self.timer = threading.Timer(max(0, deadline - time.monotonic()), self._expire)
        self.timer.daemon = True

    @classmethod
    def watch(cls, sock):
        """Watch ``sock``'s connection under the exchange in progress on this thread, if any."""
        guard = getattr(cls._current, "guard", None)
        if guard is not None:
            watched = sock.dup()
            with guard.lock:
                guard.sockets.append(watched)
                expired = guard.expired
            if expired:
                _shutdown(watched)
        return sock

    def _expire(self):
        with self.lock:
            self.expired = True
            sockets = list(self.sockets)
        for sock in sockets:
            _shutdown(sock)

    def __enter__(self):
        self._current.guard = self
        self.timer.start()
        return self

    def __exit__(self, *exc):
        self._current.guard = None
        self.timer.cancel()
        self.timer.join()  # Do not let a late callback touch a connection urllib may reuse.
        for sock in self.sockets:
            sock.close()


class _DeadlineHandler:
    """Opens connections whose sockets the current :class:`_Deadline` watches, from the moment
    they connect (before TLS, so a stalled handshake is interrupted too)."""

    def do_open(self, http_class, request, **kwargs):
        def connection(host, **options):
            opened = http_class(host, **options)
            create = opened._create_connection  # What http.client's connect() opens its socket with.
            opened._create_connection = lambda *args, **kw: _Deadline.watch(create(*args, **kw))
            return opened
        return super().do_open(connection, request, **kwargs)


class _DeadlineHTTPHandler(_DeadlineHandler, urllib.request.HTTPHandler):
    pass


class _DeadlineHTTPSHandler(_DeadlineHandler, urllib.request.HTTPSHandler):
    pass


class Registry:
    """Docker Registry HTTP API v2 lookup of a tag's digest.

    Credentials come from ``OVPERF_REGISTRY_USERNAME`` and ``OVPERF_REGISTRY_TOKEN``
    (anonymous without them), sent as Basic auth or exchanged for the bearer token a
    registry's challenge asks for. They go only to the hosts listed in
    ``OVPERF_REGISTRY_AUTH_HOSTS`` (comma-separated ``host`` or ``host:port``; set but empty,
    to none); any other registry is asked anonymously. When it is unset they go to the
    first registry this lookup uses, which ``resolve`` allows only for a run whose published
    images all come from one registry: name the registry when more than one is used. A
    separate token service must be explicitly trusted through
    ``OVPERF_REGISTRY_AUTH_ORIGINS`` (comma-separated HTTPS origins).
    """

    def __init__(self, *, username: str | None = None, token: str | None = None,
                 opener: Callable | None = None, timeout: float = 30, auth_origins=None, auth_hosts=None):
        username = os.environ.get("OVPERF_REGISTRY_USERNAME") if username is None else username
        token = os.environ.get("OVPERF_REGISTRY_TOKEN") if token is None else token
        self.basic = ("Basic " + base64.b64encode(f"{username}:{token}".encode()).decode()
                      if username and token else None)
        hosts = os.environ.get("OVPERF_REGISTRY_AUTH_HOSTS") if auth_hosts is None else auth_hosts
        if isinstance(hosts, str):
            hosts = hosts.split(",")
        # ``None``: unset, the credentials go to the first registry used. A set (even empty): those hosts only.
        self.auth_hosts = None if hosts is None else {host.strip().lower() for host in hosts if host.strip()}
        if any("/" in host or "@" in host or any(c.isspace() for c in host) for host in self.auth_hosts or ()):
            raise ConfigError("Registry auth hosts must be host or host:port names")
        self._bound: str | None = None  # With auth_hosts unset: the registry the credentials went to first.
        self.open = opener or urllib.request.build_opener(_NoRedirect, _DeadlineHTTPHandler, _DeadlineHTTPSHandler).open
        self.timeout = timeout
        self.bearer = {}
        origins = os.environ.get("OVPERF_REGISTRY_AUTH_ORIGINS", "").split(",") if auth_origins is None else auth_origins
        self.auth_origins = set()
        for origin in origins:
            if not origin.strip():
                continue
            parsed = urllib.parse.urlsplit(origin.strip())
            if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
                    or parsed.password is not None or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
                raise ConfigError("Registry auth origins must be HTTPS origins without credentials or paths")
            self.auth_origins.add((parsed.hostname, parsed.port or 443))

    def _remaining(self, deadline):
        left = deadline - time.monotonic()
        if left <= 0:
            raise ConfigError("Registry lookup deadline exceeded")
        return min(self.timeout, left)

    def _fetch(self, request, deadline):
        """``request``'s response headers and body (none for HEAD), all within ``deadline``."""
        try:
            with _Deadline(deadline), self.open(request, timeout=self._remaining(deadline)) as response:
                return response.headers, b"" if request.get_method() == "HEAD" else response.read()
        except (OSError, http.client.HTTPException):
            self._remaining(deadline)  # An exchange interrupted at its deadline fails as one.
            raise

    def _credentials_for(self, host: str) -> str | None:
        """The Basic credentials when they belong to registry ``host`` (``OVPERF_REGISTRY_AUTH_HOSTS``, else the first
        host this lookup used), else ``None``: another registry is asked anonymously."""
        if not self.basic:
            return None
        host = host.lower()
        if self.auth_hosts is not None:
            return self.basic if host in self.auth_hosts else None
        if self._bound is None:
            self._bound = host
        return self.basic if host == self._bound else None

    def _request(self, url: str, *, deadline: float, repository: str, method: str = "GET", headers: dict | None = None):
        # Bearer tokens are scoped to one repository (scope="repository:<name>:pull"): cache them per repository,
        # so alternating repositories on one registry neither thrashes nor sends a token of the wrong scope.
        key = (urllib.parse.urlsplit(url).netloc, repository)
        basic = self._credentials_for(key[0])
        for attempt in range(2):
            request = urllib.request.Request(url, method=method, headers=dict(headers or {}))
            if key in self.bearer:
                request.add_header("Authorization", "Bearer " + self.bearer[key])
            elif basic:
                request.add_header("Authorization", basic)
            try:
                return self._fetch(request, deadline)
            except urllib.error.HTTPError as error:
                challenge = error.headers.get("WWW-Authenticate", "") if error.headers else ""
                if error.code != 401 or attempt or not challenge.lower().startswith("bearer "):
                    raise
                self.bearer[key] = self._token(challenge, url, deadline, basic)
        raise AssertionError("unreachable")

    def _token(self, challenge: str, registry_url: str, deadline: float, basic: str | None = None) -> str:
        fields = dict(re.findall(r'(\w+)="([^"]*)"', challenge))
        realm = fields.pop("realm", "")
        parsed, registry = urllib.parse.urlsplit(realm), urllib.parse.urlsplit(registry_url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
                or parsed.password is not None or parsed.fragment):
            raise ConfigError("Registry token realm must be an HTTPS URL")
        origin = (parsed.hostname, parsed.port or 443)
        if origin != (registry.hostname, registry.port or 443) and origin not in self.auth_origins:
            raise ConfigError("Registry token realm is not a trusted auth origin")
        request = urllib.request.Request(realm + ("&" if parsed.query else "?") + urllib.parse.urlencode(fields))
        if basic:  # Only the credentials of the registry whose challenge this answers.
            request.add_header("Authorization", basic)
        try:
            _, body = self._fetch(request, deadline)
            body = json.loads(body)
        except ConfigError:
            raise
        except (OSError, http.client.HTTPException, ValueError) as error:
            raise ConfigError("Registry response could not be read") from error
        token = (body.get("token") or body.get("access_token")) if isinstance(body, dict) else None
        if not isinstance(token, str) or not token:
            raise ConfigError("Registry returned no bearer token")
        return token

    @staticmethod
    def _base(repository: str) -> str:
        host, path = repository.split("/", 1)
        return f"https://{host}/v2/{path}"

    def digest(self, repository: str, tag: str, *, deadline: float | None = None) -> str:
        deadline = time.monotonic() + self.timeout if deadline is None else deadline
        try:
            headers, _ = self._request(f"{self._base(repository)}/manifests/{tag}", method="HEAD", repository=repository,
                                       deadline=deadline, headers={"Accept": _MANIFESTS})
            digest = headers.get("Docker-Content-Digest", "")
        except ConfigError:
            raise
        except urllib.error.HTTPError as error:
            if error.code in (401, 403):
                raise ConfigError(f"Registry refused {repository}:{tag} (HTTP {error.code}): the run needs read "
                                  "access, through OVPERF_REGISTRY_USERNAME and OVPERF_REGISTRY_TOKEN, sent only to "
                                  "the hosts in OVPERF_REGISTRY_AUTH_HOSTS (else the first registry used)") from error
            raise ConfigError(f"Registry has no {repository}:{tag} (HTTP {error.code})") from error
        except (OSError, http.client.HTTPException, ValueError) as error:
            raise ConfigError(f"Registry could not read {repository}:{tag}: {error}") from error
        if not _DIGEST.fullmatch(digest):
            raise ConfigError(f"Registry gave no manifest digest for {repository}:{tag}")
        self._remaining(deadline)
        return digest


@dataclass(frozen=True)
class Resolved:
    reference: str
    source: str  # "recipe" or "config"
    requested: str
    platform: str | None = None


class ResolutionFailed(ConfigError):
    """A role's image could not be resolved; ``resolved`` holds the roles resolved before it."""

    def __init__(self, message: str, resolved: dict[str, Resolved]):
        super().__init__(message)
        self.resolved = resolved


def resolve(images: dict[str, str | Published], registry: Registry | None = None, *, timeout: float = 300) -> dict[str, Resolved]:
    """Each role's immutable reference: a published build's digest, or the configuration's exact image.
    A failed lookup raises :class:`ResolutionFailed` with the roles resolved until then."""
    if not 0 < timeout <= 7200:
        raise ConfigError("Registry lookup timeout must be positive and at most 7200 seconds")
    deadline = time.monotonic() + timeout
    registry = registry or (Registry() if any(isinstance(i, Published) for i in images.values()) else None)
    hosts = sorted({image.repository.split("/", 1)[0].lower() for image in images.values() if isinstance(image, Published)})
    if getattr(registry, "basic", None) and getattr(registry, "auth_hosts", ()) is None and len(hosts) > 1:
        # Before any request: never guess which of them the login belongs to.
        raise ResolutionFailed(f"Registry credentials are set and the images come from {len(hosts)} registries "
                               f"({', '.join(hosts)}): set OVPERF_REGISTRY_AUTH_HOSTS to the ones they belong to", {})
    resolved, digests = {}, {}
    for name, image in images.items():
        if isinstance(image, str):
            resolved[name] = Resolved(image, "config", image)
            continue
        if (image.repository, image.version) not in digests:
            try:
                digests[image.repository, image.version] = registry.digest(image.repository, image.version,
                                                                           deadline=deadline)
            except ConfigError as error:
                raise ResolutionFailed(str(error), resolved) from error
        resolved[name] = Resolved(f"{image.repository}@{digests[image.repository, image.version]}", "recipe",
                                  str(image), image.publisher.platform)
    return resolved


class PreparationFailed(RuntimeError):
    """Image preparation stopped; ``evidence`` holds what was resolved and done until then."""

    def __init__(self, message: str, evidence: dict):
        super().__init__(message)
        self.evidence = evidence


class Provisioner(Protocol):
    """Makes resolved images present where an execution backend runs them."""

    def provision(self, nodes: dict, wanted: dict[str, dict[str, str | None]], remaining: Callable[[], float], *, owner=None) -> dict:
        """``wanted`` maps node -> reference -> expected platform (or None); ``remaining()``
        gives the seconds left (raising once none are). Returns per node and reference what
        was found or pulled; raises :class:`PreparationFailed` with what was done so far.
        ``owner``, when given, is the active RunSession that supervises pulls."""


class DockerHosts:
    """Docker hosts reached locally or over SSH.

    Hosts are prepared in parallel (``max_concurrency`` at a time), each host's images one
    after another so they do not compete for its bandwidth. A present image is not pulled
    again. A registry reference is pulled through the node's transport (and its registry
    credentials); a local image ID must already be loaded. Every image is then verified by
    its digest, and by its platform when one is expected. The first failure stops the other
    hosts at their next step (a pull in progress finishes or times out) and is the one
    reported. An owning session supervises pulls and retains its own connections; other
    connections are closed here.
    """

    def __init__(self, max_concurrency: int = 4):
        self.max_concurrency = max_concurrency

    def provision(self, nodes, wanted, remaining, *, owner=None):
        aliases, first, lock = sorted(wanted), [], threading.Lock()
        evidence = {alias: {} for alias in aliases}

        def left():
            if first:
                raise RuntimeError("Image preparation stopped: another host failed")
            return remaining()

        def host(alias):
            try:
                self._host(alias, nodes[alias], wanted[alias], left, evidence[alias], owner=owner)
            except BaseException as error:
                with lock:
                    first.append(error)
                raise

        with ThreadPoolExecutor(max_workers=max(1, min(self.max_concurrency, len(aliases)))) as pool:
            for future in [pool.submit(host, alias) for alias in aliases]:
                future.exception()
        if first:
            raise PreparationFailed(str(first[0]), evidence) from first[0]
        return evidence

    @staticmethod
    def _host(alias, node, references, remaining, evidence, *, owner=None):
        from .coordination import PreparedHost, PreflightFailure

        transport = owner.agents[alias].transport if owner is not None else node.make_transport()
        try:
            prepared = PreparedHost(transport, timeout=lambda: min(60, remaining()))
            for reference, platform in sorted(references.items()):
                started = time.monotonic()
                # A JSON projection: the only inspect form the authenticated Docker path accepts.
                found = transport.run(["docker", "image", "inspect", "--format", '{"id":{{json .Id}}}', reference],
                                      timeout=min(60, remaining()))
                if found.returncode and (found.handshake_error or found.connection_lost or found.returncode in (124, 255)):
                    raise PreflightFailure(f"{alias}: could not check for {reference}: {found.stderr[-500:]}")
                if found.returncode:
                    if reference.startswith("sha256:"):
                        raise PreflightFailure(f"{alias}: image {reference} is not loaded and cannot be pulled")
                    print(f"{alias}: pulling {reference}", flush=True)
                    result = (owner.pull_image(alias, reference, timeout=remaining()) if owner is not None
                              else transport.run(["docker", "pull", reference], timeout=remaining()))
                    if result.returncode:
                        raise PreflightFailure(f"{alias}: docker pull failed (exit {result.returncode}): "
                                               + result.stderr[-2000:])
                image = prepared.image(reference)
                actual = f"{image.get('os')}/{image.get('architecture')}"
                if platform and actual != platform:
                    raise PreflightFailure(f"{alias}: {reference} is {actual}, expected {platform}")
                evidence[reference] = {"image_id": image["id"], "pulled": bool(found.returncode),
                                       "seconds": round(time.monotonic() - started, 3)}
        finally:
            if owner is None and hasattr(transport, "close"):
                transport.close()


# The provisioner of each node transport. A Kubernetes backend would add its own: pods name
# the resolved digest and the kubelet pulls it, so it only verifies each pod's image ID.
PROVISIONERS: dict[str, Provisioner] = {"local": DockerHosts(), "ssh": DockerHosts()}


def provision(nodes: dict, wanted: dict[str, dict[str, str | None]], *, timeout: float = 1800, owner=None) -> dict:
    """Make every image present on its node (``wanted``: node -> reference -> platform),
    each node through the provisioner of its transport, within one deadline.
    Pass the active ``owner`` session to stop pulls when its host ownership is lost.
    Returns per node and reference the image ID, whether it was pulled and how long it took.
    """
    if not 0 < timeout <= 7200:
        raise ConfigError("Image preparation timeout must be positive and at most 7200 seconds")
    deadline = time.monotonic() + timeout

    def remaining():
        if owner is not None:
            owner.check()
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("Image preparation deadline exceeded")
        return left

    backends = {}
    for alias in wanted:
        transport = nodes[alias].transport
        if transport not in PROVISIONERS:
            raise ConfigError(f"No image provisioner for {transport} nodes ({alias})")
        backends.setdefault(transport, {})[alias] = wanted[alias]
    evidence = {}
    for transport, subset in sorted(backends.items()):
        try:
            evidence.update(PROVISIONERS[transport].provision(nodes, subset, remaining, owner=owner))
        except PreparationFailed as failure:
            raise PreparationFailed(str(failure), {**evidence, **failure.evidence}) from failure
    return evidence


def prepare(nodes: dict, roles: dict, *, registry: Registry | None = None, timeout: float = 1800, ownership=None):
    """Resolve each role's image and make it present on the role's node, before any attempt.

    Returns the roles with immutable images, and the evidence a run records: for each role
    where its image came from and what it resolved to, and for each node what it pulled.
    ``ownership`` yields the session that claims hosts and supervises provisioning.
    Any failure raises :class:`PreparationFailed` with the evidence gathered until then.
    """
    deadline = time.monotonic() + timeout

    def provenance(resolved):
        """Each role's source and requested image, and the reference it resolved to, if it did."""
        return {name: ({"source": resolved[name].source, "requested": resolved[name].requested,
                        "reference": resolved[name].reference} if name in resolved else
                       {"source": "config" if isinstance(role.image, str) else "recipe", "requested": str(role.image)})
                for name, role in roles.items()}

    try:
        resolved = resolve({name: role.image for name, role in roles.items()}, registry, timeout=min(300, timeout))
    except ConfigError as error:
        raise PreparationFailed(f"Image resolution failed: {error}",
                                {"roles": provenance(getattr(error, "resolved", {})), "hosts": {}}) from error
    sources = provenance(resolved)
    wanted = {}
    for name, role in roles.items():
        reference, platform = resolved[name].reference, resolved[name].platform
        expected = wanted.setdefault(role.node, {}).get(reference)
        if expected and platform and expected != platform:
            raise PreparationFailed(f"{reference} is expected to be both {expected} and {platform}",
                                    {"roles": sources, "hosts": {}})
        wanted[role.node][reference] = expected or platform  # Roles sharing an image keep its platform check.
    hosts = {}
    try:
        with ownership if ownership is not None else nullcontext() as owner:
            hosts = provision(nodes, wanted, timeout=deadline - time.monotonic(), owner=owner)
    except PreparationFailed as failure:
        raise PreparationFailed(str(failure), {"roles": sources, "hosts": failure.evidence}) from failure
    except Exception as error:
        # Claiming or releasing the hosts failed (an unconfirmed cleanup, a lost lease): what each host
        # verified or pulled is kept, and the run records it.
        raise PreparationFailed(str(error) or type(error).__name__, {"roles": sources, "hosts": hosts}) from error
    roles = {name: replace(role, image=resolved[name].reference) for name, role in roles.items()}
    return roles, {"roles": sources, "hosts": hosts}
