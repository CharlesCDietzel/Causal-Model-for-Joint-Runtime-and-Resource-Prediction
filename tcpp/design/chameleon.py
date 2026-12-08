"""Chameleon leases via python-chi, cluster provisioning, the batch runner and calibration.

The steps of one batch, in order (`execute_batch` runs them all and always releases the lease):

1. `provision`: reserve nodes, launch one bare-metal server per node, attach a floating IP to
   the first (the head), wait for SSH, and let the nodes reach each other (SSH keys and the
   image's firewalld, which otherwise admits only SSH).
2. `prepare_nodes`: copy the repository, install packages (fio, iperf3, DCGM on GPU nodes)
   and `uv sync`.
3. `calibrate`: on first use of a node type, measure cores, memory, disk and network
   bandwidth, and on GPU nodes the all-reduce bus bandwidth B_ic(n_g, m). Cached per type.
4. `run_batch`: run every slot of a `BatchPlan` on its nodes, in planned order per node,
   concurrently where the plan overlaps them, and copy each run's results back.
5. `Cluster.release`: delete the lease and charge the SUs actually used to the budget.

python-chi is imported on first use, so tests can put a stand-in in its place. Lease calls
need a Chameleon project and credentials in the environment (an application credential's
RC file). SSH and rsync run as local subprocesses through the head node's floating IP.
"""

from __future__ import annotations

import hashlib
import json
import shlex
import shutil
import subprocess
import threading
import time
import urllib.request
import zipfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from tcpp.collect import store
from tcpp.design.packing import CPU_RATE, GPU_RATE, MAX_LEASE_HOURS, BatchPlan, Budget, Slot
from tcpp.mechanisms.gpu import Interconnect
from tcpp.model import Config, GiB, Machine, MiB

CALIBRATION_FIO_SECONDS = 30
CALIBRATION_IPERF_SECONDS = 15
CHI_API_VERSION = "1.0"
SSH_USER = "cc"
CPU_IMAGE = "CC-Ubuntu24.04"
GPU_IMAGE = "CC-Ubuntu24.04-CUDA"  # CC-Ubuntu26.04-CUDA13 failed to boot on gpu_v100
REMOTE_REPO = "~/tcpp"
REPO_EXCLUDES = (".venv", ".git", "__pycache__", ".pytest_cache", ".ruff_cache", "results")
SETUP_HOURS = 0.75  # boot, package install and calibration, on top of the plan's makespan
ALLREDUCE_BYTES = 512 * 2**20  # an int: it goes on a command line
ALLREDUCE_PORT = 29400

# Spark as the listener is built against (build.sbt), checked against Apache's published hash.
SPARK_VERSION = "3.5.1"
SPARK_URL = (f"https://archive.apache.org/dist/spark/spark-{SPARK_VERSION}/"
             f"spark-{SPARK_VERSION}-bin-hadoop3.tgz")
SPARK_SHA512 = ("3d8e3f082c602027d540771e9eba9987f8ea955e978afc29e1349eb6e3f9fe32"
                "543e3d3de52dff048ebbd789730454c96447c86ff5b60a98d72620a0f082b355")
SPARK_HOME = "/opt/spark"
SPARK_TARBALL = "~/spark.tgz"
# The tarball, fetched once here (`fetch_spark`) and uploaded to each lease: the head's
# download from the Apache archive took 40 minutes on the smoke lease (about 150 KB/s).
SPARK_CACHE = Path.home() / ".cache" / "tcpp" / f"spark-{SPARK_VERSION}-bin-hadoop3.tgz"
SPARK_EVENTS_DIR = "/home/cc/tcpp-events"  # spark.tcpp.output: where the listener writes
JAVA_PACKAGE = "openjdk-17-jre-headless"  # Spark 3.5 runs on Java 8, 11 or 17
# What jobs/tpcds_data.py needs to compile the TPC-DS kit's dsdgen on a Spark node.
KIT_PACKAGES = ("gcc", "make", "flex", "bison")
LISTENER_JAR = Path("tcpp/collect/listener/target/scala-2.12/tcpp-listener_2.12-0.1.0.jar")
REMOTE_LISTENER_JAR = "~/tcpp-listener.jar"

Runner = Callable[..., subprocess.CompletedProcess]


def _use_chi_api() -> None:
    """Fix python-chi's API version so getters return 1.0 objects, not pre-1.0 dicts.

    Getters such as ``lease.get_lease`` and ``server.get_server`` branch on
    ``context.version >= "1.0"``. python-chi 1.2.11 already defaults to "1.1", which gives
    the same types; setting it here keeps them if a later release changes the default.
    Set on every entry point because python-chi is imported lazily.
    """
    from chi import context

    context.version = CHI_API_VERSION


def use_site(site: str) -> None:
    """Point python-chi at one site, e.g. "CHI@UC". Credentials must be for that site."""
    _use_chi_api()
    import chi

    chi.use_site(site)


def available_node_types() -> list[str]:
    """Node types are unknown in advance, so the scheduler reads them at lease time."""
    _use_chi_api()
    from chi import hardware

    return sorted(hardware.get_node_types())


def create_lease(name: str, node_type: str, nodes: int, hours: float, wait: bool = True):
    """Reserve ``nodes`` nodes for ``hours`` hours. Spends SUs from when it becomes active."""
    if hours > MAX_LEASE_HOURS:
        raise ValueError(f"a lease cannot exceed {MAX_LEASE_HOURS} hours; split the plan first")
    _use_chi_api()
    from chi import lease

    reservation = lease.Lease(name, duration=timedelta(hours=hours))
    reservation.add_node_reservation(amount=nodes, node_type=node_type)
    reservation.submit(wait_for_active=wait, idempotent=True)
    return reservation


def create_lease_for(plan: BatchPlan, name: str, wait: bool = True):
    return create_lease(name, plan.node_type, plan.lease_nodes, plan.makespan, wait)


def release_lease(reservation, attempts: int = 5, retry_wait: float = 30.0) -> None:
    """End the lease as soon as its batch finishes: idle nodes cost as much as busy ones.

    Deleting an active lease stops its charges for the remaining time and terminates its
    servers. Blazar can time out (504) on a delete that still goes through, so a failed
    delete counts as done once the lease is gone, and is retried otherwise.
    """
    lease_id = getattr(reservation, "id", None)
    for attempt in range(1, attempts + 1):
        try:
            reservation.delete()
            return
        except Exception:
            if lease_id and _lease_gone(lease_id):
                return
            if attempt == attempts:
                raise
            time.sleep(retry_wait)


def _lease_gone(lease_id: str) -> bool:
    """Whether Blazar no longer has the lease; False when that cannot be told."""
    from chi import lease

    try:
        lease.get_lease(lease_id)
    except Exception as error:  # noqa: BLE001 - python-chi reports a missing lease this way
        return "not found" in str(error).lower()
    return False


def su_rate(gpu_count: int) -> float:
    return GPU_RATE if gpu_count > 0 else CPU_RATE


# Cluster: SSH and file copies through the head node.


class RemoteCommandError(subprocess.CalledProcessError):
    """A command that failed on a node, shown with its host and the end of its output."""

    def __init__(self, returncode, cmd, output=None, stderr=None, host: str = ""):
        super().__init__(returncode, cmd, output, stderr)
        self.host = host

    def __str__(self) -> str:
        command = self.cmd[-1] if isinstance(self.cmd, list) else str(self.cmd)
        first = command.strip().splitlines()[0] if command.strip() else ""
        shown = "\n".join(part for part in (self.stderr, self.output) if part)[-2000:]
        return (f"exit {self.returncode} on {self.host}: {first[:200]}"
                + (f"\n--- remote output (end) ---\n{shown}" if shown else ""))


@dataclass
class Cluster:
    """A provisioned lease. ``hosts`` are private addresses, the head first.

    Only the head has a public (floating) IP; the other nodes are reached through it. SSH
    uses a known_hosts file of its own, because floating IPs are reused across servers and a
    stale entry in ~/.ssh/known_hosts would refuse the connection.
    """

    name: str
    node_type: str
    rate: float
    floating_ip: str
    hosts: list[str]
    key_file: str
    lease: object = None
    servers: list = field(default_factory=list)
    user: str = SSH_USER
    known_hosts: str | None = None
    runner: Runner = subprocess.run
    started: float = field(default_factory=time.time)
    hours: float = 0.0
    released_su: float | None = None
    lease_id: str = ""
    # A lease made outside this run (`provision`'s ``lease_id``): release() leaves it and
    # its servers running, for the next script to attach to.
    attached: bool = False

    def __post_init__(self) -> None:
        # Kept apart from the lease object: python-chi sets Lease.id to None on delete.
        if not self.lease_id:
            self.lease_id = str(getattr(self.lease, "id", "") or "")

    @property
    def head(self) -> str:
        return self.hosts[0]

    @property
    def deadline(self) -> float | None:
        """When the lease ends, in time.time() seconds, if its length is known."""
        return self.started + self.hours * 3600.0 if self.hours else None

    @property
    def known_hosts_file(self) -> Path:
        """Host keys for this lease only: a new lease's servers have new keys, often behind
        the same floating IP, so a file shared between leases would refuse them."""
        if self.known_hosts:
            return Path(self.known_hosts)
        lease = self.lease_id or f"{int(self.started)}"
        return Path.home() / ".ssh" / f"known_hosts_tcpp_{self.name}_{lease}"

    def _options(self) -> list[str]:
        known = self.known_hosts_file
        return ["-i", self.key_file, "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={known}",
                "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30"]

    def _address(self, host: str) -> str:
        return self.floating_ip if host == self.head else host

    def _transport(self, host: str) -> list[str]:
        """The ssh command up to, not including, the destination."""
        options = self._options()
        if host == self.head:
            return ["ssh", *options]
        jump = shlex.join(["ssh", *options, "-W", "%h:%p", f"{self.user}@{self.floating_ip}"])
        return ["ssh", *options, "-o", f"ProxyCommand={jump}"]

    def ssh_command(self, host: str) -> list[str]:
        return [*self._transport(host), f"{self.user}@{self._address(host)}"]

    def run(self, host: str, command: str, check: bool = True,
            timeout: float | None = None) -> subprocess.CompletedProcess:
        """Run ``command`` on ``host``. With ``check``, a failure raises `RemoteCommandError`."""
        argv = [*self.ssh_command(host), command]
        result = self.runner(argv, capture_output=True, text=True, check=False, timeout=timeout)
        if check and result.returncode != 0:
            raise RemoteCommandError(result.returncode, argv, result.stdout, result.stderr,
                                     host=host)
        return result

    def run_all(self, command: str, check: bool = True) -> list[subprocess.CompletedProcess]:
        """Run on every node at once; results in host order."""
        with ThreadPoolExecutor(max_workers=len(self.hosts)) as pool:
            return list(pool.map(lambda host: self.run(host, command, check), self.hosts))

    def _rsync(self, host: str, source: str, destination: str, excludes=()) -> None:
        self.runner(["rsync", "-az", *(f"--exclude={e}" for e in excludes),
                     "-e", shlex.join(self._transport(host)), source, destination],
                    capture_output=True, text=True, check=True)

    def push(self, local: str | Path, remote: str, hosts: Sequence[str] | None = None,
             excludes: Sequence[str] = ()) -> None:
        """Copy a local directory's contents to ``remote`` on each host."""
        source = str(local).rstrip("/") + "/"
        for host in hosts or self.hosts:
            self._rsync(host, source, f"{self.user}@{self._address(host)}:{remote}", excludes)

    def push_file(self, local: str | Path, remote: str,
                  hosts: Sequence[str] | None = None) -> None:
        """Copy one local file to ``remote`` on each host."""
        for host in hosts or self.hosts:
            self._rsync(host, str(local), f"{self.user}@{self._address(host)}:{remote}")

    def pull(self, host: str, remote: str, local: str | Path) -> None:
        """Copy a remote directory's contents into ``local``."""
        Path(local).mkdir(parents=True, exist_ok=True)
        self._rsync(host, f"{self.user}@{self._address(host)}:{remote.rstrip('/')}/",
                    str(local).rstrip("/") + "/")

    def wait_for_ssh(self, timeout: float = 900.0, interval: float = 15.0) -> None:
        """Bare-metal servers report ACTIVE before sshd is up; poll each node until it answers."""
        give_up = time.time() + timeout
        for host in self.hosts:
            while (attempt := self.run(host, "true", check=False)).returncode != 0:
                if time.time() > give_up:
                    last = (attempt.stderr or "").strip().splitlines()
                    raise TimeoutError(f"no SSH to {host} after {timeout:.0f} s"
                                       + (f"; last error: {last[-1]}" if last else ""))
                time.sleep(interval)

    def connect_nodes(self) -> None:
        """Let the nodes reach one another: SSH between any two, and any port between them.

        The head makes a key for the lease, trusted by every node including itself (Spark's
        start scripts SSH to the master too), and copies it to the others: a partition whose
        first host is not the head starts its own Spark cluster from that host. Chameleon
        images run firewalld admitting only SSH, which would block Spark, NCCL and iperf3
        between nodes, so each node puts the others' private addresses in firewalld's
        trusted zone for the life of the lease. Both the running and the permanent rules:
        a runtime rule alone is lost when firewalld reloads, which cut one CHI@NCAR node
        off from its peers' shuffle fetches mid-lease (2026-12-08).
        """
        key = self.run(self.head, "test -f ~/.ssh/id_cluster || ssh-keygen -q -t ed25519 -N '' "
                                  "-f ~/.ssh/id_cluster; cat ~/.ssh/id_cluster.pub").stdout.strip()
        trust = f"grep -qxF {shlex.quote(key)} ~/.ssh/authorized_keys || " \
                f"echo {shlex.quote(key)} >> ~/.ssh/authorized_keys"
        config = (f"Host {' '.join(self.hosts)}\n  IdentityFile ~/.ssh/id_cluster\n"
                  "  StrictHostKeyChecking accept-new\n")
        ssh_config = (f"grep -q id_cluster ~/.ssh/config 2>/dev/null || "
                      f"printf %s {shlex.quote(config)} >> ~/.ssh/config")
        peers = " ".join(self.hosts)
        firewall = ("if command -v firewall-cmd >/dev/null && sudo firewall-cmd --state "
                    f">/dev/null 2>&1; then for peer in {peers}; do for keep in '' "
                    "--permanent; do sudo firewall-cmd $keep --zone=trusted "
                    "--add-source=$peer/32 >/dev/null 2>&1 || true; done; done; fi")
        self.run_all(f"{trust}; {ssh_config}; {firewall}")
        if len(self.hosts) > 1:
            self.run(self.head, " && ".join(
                f"scp -q ~/.ssh/id_cluster ~/.ssh/id_cluster.pub {host}:.ssh/"
                for host in self.hosts[1:]))

    def release(self, budget: Budget | None = None) -> float:
        """Delete the lease and charge the SUs used, from activation to now. Idempotent."""
        if self.released_su is not None:
            return self.released_su
        if self.lease is not None and not self.attached:
            release_lease(self.lease)
        if not self.known_hosts and not self.attached:  # our own file; its servers are gone
            self.known_hosts_file.unlink(missing_ok=True)
        hours = (time.time() - self.started) / 3600.0
        self.released_su = len(self.hosts) * hours * self.rate
        if budget is not None:
            budget.charge(self.lease_id or self.name, self.released_su)
        return self.released_su


def _server_fault(server) -> str:
    """Nova's fault message for a server in ERROR, or "" if there is none to read."""
    try:
        from chi.clients import nova

        fault = getattr(nova().servers.get(server.id), "fault", None) or {}
        return str(fault.get("message", ""))[:300]
    except Exception:  # noqa: BLE001 - diagnostics only, never the reason to fail
        return ""


def _server_address(server, kind: str) -> str:
    for addresses in server.addresses.values():
        for address in addresses:
            if isinstance(address, dict) and address.get("OS-EXT-IPS:type") == kind:
                return address["addr"]
    raise RuntimeError(f"server {server.name} has no {kind} address")


def wait_for_server(server, waits: int = 3) -> None:
    """Wait for a launch to end, in ACTIVE or ERROR, through up to ``waits`` of python-chi's
    timeouts (20 minutes each). It raises on its timeout although the server may still be
    building, as one of eight at CHI@NCAR was after 20 minutes (2026-12-08)."""
    for attempt in range(1, waits + 1):
        try:
            server.wait(show=None)  # returns, without raising, on ERROR
            return
        except Exception as error:  # noqa: BLE001 - python-chi's ServiceError on timeout
            if "Timeout" not in str(error) or attempt == waits:
                raise
            print(f"server {server.name} still building after a wait; waiting again",
                  flush=True)


def lease_end(reservation) -> datetime:
    """A python-chi lease's end, in UTC: Blazar gives it as text, python-chi sometimes not."""
    end = reservation.end_date
    if isinstance(end, datetime):
        return end if end.tzinfo else end.replace(tzinfo=UTC)
    text = str(end).replace("T", " ").split(".")[0].removesuffix("Z")
    return datetime.strptime(text[:16], "%Y-%m-%d %H:%M").replace(tzinfo=UTC)


def provision(
    name: str,
    node_type: str,
    nodes: int,
    hours: float,
    *,
    key_name: str,
    key_file: str,
    site: str = "CHI@UC",
    gpus: int = 0,
    image: str | None = None,
    floating_ip: str | None = None,
    rate: float | None = None,
    runner: Runner = subprocess.run,
    ssh_timeout: float = 900.0,
    launch_attempts: int = 3,
    retry_wait: float = 300.0,
    lease_id: str | None = None,
    build_waits: int = 3,
) -> Cluster:
    """Reserve ``nodes`` nodes and return them as a reachable `Cluster`.

    Launches one bare-metal server per node with ``image`` (CC-Ubuntu24.04, or its CUDA
    variant when ``gpus`` > 0) and SSH key ``key_name``, which must exist at ``site``;
    ``key_file`` is its private key here. ``floating_ip`` reuses an address already
    allocated to the project; without one, a free address is allocated.

    A launch can fail transiently, for instance on a node still being cleaned after its
    previous server: a server that lands in ERROR is deleted and launched again after
    ``retry_wait`` seconds, up to ``launch_attempts`` launches per node. If any step still
    fails, the lease is deleted before the error propagates, so a failed launch stops
    costing SUs; the error names nova's fault message and the physical nodes used.

    ``lease_id`` attaches to an active lease made beforehand instead of creating one. Its
    servers named ``{name}-{i}`` that are already ACTIVE are reused, so a second script
    on the same lease skips provisioning. Neither the lease nor its servers are deleted,
    on failure or on `Cluster.release`; ``hours`` is then the time left in the lease.
    """
    use_site(site)
    attached = lease_id is not None
    if attached:
        from chi import lease as chi_lease

        reservation = chi_lease.get_lease(lease_id)
        hours = max((lease_end(reservation) - datetime.now(UTC)).total_seconds() / 3600.0, 0.0)
    else:
        reservation = create_lease(name, node_type, nodes, hours)
    started = time.time()
    try:
        from chi import server

        reservation_id = reservation.node_reservations[0]["id"]

        running = []
        if attached:
            running = [s for s in server.list_servers()
                       if s.name.startswith(f"{name}-") and s.status in ("ACTIVE", "BUILD")]

        def existing(server_name: str):
            """The server running as ``server_name`` or a relaunch of it (``-retryN``).

            One still building is waited for below, not launched twice.
            """
            for found in running:
                if found.name == server_name or found.name.startswith(f"{server_name}-retry"):
                    return found
            return None

        def launch(server_name: str):
            launched = server.Server(server_name, reservation_id=reservation_id,
                                     image_name=image or (GPU_IMAGE if gpus else CPU_IMAGE),
                                     key_name=key_name)
            launched.submit(wait_for_active=False, show=None, idempotent=True)
            return launched

        servers = [existing(f"{name}-{i}") or launch(f"{name}-{i}") for i in range(nodes)]
        for i in range(nodes):
            for attempt in range(1, launch_attempts + 1):
                wait_for_server(servers[i], build_waits)
                if servers[i].status == "ACTIVE":
                    break
                fault = _server_fault(servers[i])
                if attempt == launch_attempts:
                    raise RuntimeError(f"server {servers[i].name} ended in status "
                                       f"{servers[i].status} after {attempt} launches: {fault}")
                print(f"server {servers[i].name} in {servers[i].status} ({fault}); "
                      f"relaunching in {retry_wait:.0f} s", flush=True)
                servers[i].delete(idempotent=True, delete_ips=False)  # keep the floating IP
                time.sleep(retry_wait)
                servers[i] = launch(f"{name}-{i}-retry{attempt}")
        try:
            _server_address(servers[0], "floating")  # a reused head keeps its address
        except RuntimeError:
            servers[0].associate_floating_ip(floating_ip)
        cluster = Cluster(
            name=name, node_type=node_type, rate=rate if rate is not None else su_rate(gpus),
            floating_ip=floating_ip or _server_address(servers[0], "floating"),
            hosts=[_server_address(s, "fixed") for s in servers], key_file=key_file,
            lease=reservation, servers=servers, runner=runner, started=started, hours=hours,
            attached=attached)
        cluster.wait_for_ssh(ssh_timeout)
        cluster.connect_nodes()
        return cluster
    except BaseException as error:
        launched = [f"{s.name} on {getattr(s, 'hypervisor_hostname', None) or '?'}"
                    for s in locals().get("servers", [])]
        if launched:  # which physical nodes, to spot one that keeps failing
            error.add_note("servers: " + ", ".join(launched))
        if not attached:
            release_lease(reservation)
        raise


def node_setup_script(gpu: bool, spark: bool = False, dcgm: bool = False,
                      repo: str = REMOTE_REPO) -> str:
    """Packages and the Python environment a node needs, after the repository is copied.

    The images' package lists go stale, so `apt-get update` comes first. torch comes from
    the CUDA 12.6 index pinned in pyproject.toml, which matches the images' driver and still
    supports the V100.

    ``spark`` installs Java and Spark into SPARK_HOME from the tarball `prepare_nodes` puts
    at SPARK_TARBALL, checking its hash, and adds the listener jar to Spark's classpath. It
    also installs the TPC-DS kit's build tools (KIT_PACKAGES).

    ``dcgm`` installs DCGM with its profiling module (a separate package in DCGM 4), for SM
    activity and PCIe and NVLink traffic. No model term reads those, so it is for diagnostic
    runs; without it `GpuSampler` uses nvidia-smi, which gives memory and utilization.
    """
    if dcgm and not gpu:
        raise ValueError("DCGM needs a GPU node")
    packages = ["fio", "iperf3"]
    if spark:
        packages += [JAVA_PACKAGE, *KIT_PACKAGES]
    if dcgm:
        packages += ["datacenter-gpu-manager-4-cuda12",
                     "datacenter-gpu-manager-4-proprietary-cuda12"]
    lines = [
        "set -euo pipefail",
        "sudo apt-get update -q >/dev/null",
        f"sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q {' '.join(packages)} "
        ">/dev/null",
    ]
    if dcgm:
        lines += ["sudo systemctl daemon-reload", "sudo systemctl enable --now nvidia-dcgm"]
    if spark:
        lines += [
            f"if [ ! -x {SPARK_HOME}/sbin/start-master.sh ]; then",
            f'  echo "{SPARK_SHA512}  {SPARK_TARBALL.replace("~", "$HOME")}" '
            "| sha512sum -c --quiet",
            f'  sudo mkdir -p {SPARK_HOME} && sudo chown "$USER:$USER" {SPARK_HOME}',
            f"  tar -xzf {SPARK_TARBALL} -C {SPARK_HOME} --strip-components=1",
            "fi",
            f"cp {REMOTE_LISTENER_JAR} {SPARK_HOME}/jars/",
            f"mkdir -p {SPARK_EVENTS_DIR}",
        ]
    lines += [
        "command -v uv >/dev/null || test -x ~/.local/bin/uv || "
        "curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null",
        'export PATH="$HOME/.local/bin:$PATH"',
        f"cd {repo}",
        "uv sync --extra gpu" if gpu else "uv sync",
    ]
    return "\n".join(lines) + "\n"


def spark_distribute_script(workers: Sequence[str]) -> str:
    """Run on the head: check the uploaded Spark tarball and copy it to the workers.

    `prepare_nodes` uploads the tarball to the head alone; the workers get it over the
    private network (with the key `Cluster.connect_nodes` set up), which is much faster.
    """
    tarball = SPARK_TARBALL.replace("~", "$HOME")
    lines = [
        "set -euo pipefail",
        f'echo "{SPARK_SHA512}  {tarball}" | sha512sum -c --quiet',
    ]
    lines += [f"scp -q {tarball} {host}:spark.tgz &" for host in workers]
    if workers:
        lines.append("wait")
    return "\n".join(lines) + "\n"


# Every class the cluster setup names (spark.extraListeners, spark.plugins): Spark fails to
# start, and so every run fails, if one is missing.
LISTENER_CLASSES = ("org/apache/spark/tcpp/TcppListener.class",
                    "org/apache/spark/tcpp/TcppPlugin.class")


def _sha512(path: Path) -> str:
    digest = hashlib.sha512()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_spark(path: str | Path = SPARK_CACHE, url: str = SPARK_URL) -> Path:
    """The Spark tarball at ``path``, downloaded first if it is not there; hash checked.

    Run it before a lease starts: the download is slow, and a lease pays for every minute.
    """
    path = Path(path)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "tscm-fetch"})
        with urllib.request.urlopen(request) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
        partial.replace(path)
    if _sha512(path) != SPARK_SHA512:
        raise ValueError(f"{path} does not match Spark {SPARK_VERSION}'s SHA-512; delete it "
                         "and fetch again")
    return path


def spark_inputs(repo: str | Path = ".", listener_jar: str | Path | None = None,
                 tarball: str | Path | None = None, fetch: bool = True) -> tuple[Path, Path]:
    """The listener jar and Spark tarball a Spark lease needs, checked before it starts.

    With ``fetch``, a missing tarball is downloaded (`fetch_spark`); otherwise it raises.
    """
    jar = _listener_jar(repo, listener_jar)
    path = Path(tarball) if tarball else SPARK_CACHE
    if not path.is_file() and not fetch:
        raise FileNotFoundError(f"Spark tarball {path} not found; run chameleon.fetch_spark()")
    return jar, fetch_spark(path)


def _listener_jar(repo: str | Path, listener_jar: str | Path | None) -> Path:
    jar = Path(listener_jar) if listener_jar else Path(repo) / LISTENER_JAR
    build = "run `sbt package` or build.sh in tcpp/collect/listener first"
    if not jar.is_file():
        raise FileNotFoundError(f"listener jar {jar} not found; {build}")
    try:
        with zipfile.ZipFile(jar) as archive:
            missing = set(LISTENER_CLASSES) - set(archive.namelist())
    except zipfile.BadZipFile as error:
        raise ValueError(f"listener jar {jar} is not a jar; {build}") from error
    if missing:
        raise ValueError(f"listener jar {jar} lacks {sorted(missing)}, an older build; {build}")
    return jar


def prepare_nodes(cluster: Cluster, repo: str | Path, gpu: bool, *, spark: bool = False,
                  dcgm: bool = False, listener_jar: str | Path | None = None,
                  spark_tarball: str | Path | None = None) -> None:
    """Copy the repository (and for Spark, Spark and the listener) to every node, then set up.

    With ``spark``, the listener jar must be built first (``sbt package`` in
    tcpp/collect/listener); ``listener_jar`` defaults to where sbt puts it in ``repo``. The
    Spark tarball (``spark_tarball``, by default SPARK_CACHE) must be here already: check
    both with `spark_inputs` before the lease starts, which also fetches the tarball.
    """
    if spark:
        jar, tarball = spark_inputs(repo, listener_jar, spark_tarball, fetch=False)
    script = node_setup_script(gpu, spark, dcgm)  # validates the options before any copying
    cluster.push(repo, REMOTE_REPO, excludes=REPO_EXCLUDES)
    if spark:
        cluster.push_file(jar, REMOTE_LISTENER_JAR)
        cluster.push_file(tarball, SPARK_TARBALL, hosts=[cluster.head])
        distribute = spark_distribute_script(cluster.hosts[1:])
        cluster.run(cluster.head, f"bash -c {shlex.quote(distribute)}")
    cluster.run_all(f"bash -c {shlex.quote(script)}")


# The batch runner.


@dataclass(frozen=True)
class RunCommand:
    """What one slot runs, on the first of its hosts.

    ``setup`` runs first, for example `spark_partition_script` for the slot's hosts, or
    `between_runs_script` when the hosts were used by an earlier slot. ``results`` is a
    remote directory copied back afterwards. ``teardown`` runs last, whatever happened,
    for example `spark_teardown_script`, so no daemon outlives its run.
    """

    command: str
    results: str
    setup: str | None = None
    teardown: str | None = None


# A run's time limit is timeout_factor x its P75 duration, but never under MIN_RUN_SECONDS:
# Spark start-up alone is most of a short run. Setup and teardown have their own limit: on
# the smoke lease, setup (stopping daemons, flushing freshly written data, starting a
# cluster) outlasted a 2-minute run limit, and the run never started.
MIN_RUN_SECONDS = 300.0
SETUP_SECONDS = 600.0


def run_limit(hours_p75: float, timeout_factor: float) -> float:
    """Seconds a run may take, before any cap from the lease's end."""
    return max(hours_p75 * 3600.0 * timeout_factor, MIN_RUN_SECONDS)


@dataclass
class RunRecord:
    """What happened to one slot. ``returncode`` is None if it timed out or never started."""

    run_id: str
    job_id: str
    phase: str
    lease_id: str
    hosts: tuple[str, ...]
    sharing_mode: str
    co_runners: tuple[str, ...]
    start_time: float
    end_time: float
    returncode: int | None
    results: str
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def row_fields(self) -> dict:
        """Fields for `store.run_row`, which adds the configuration's own columns.

        ``co_runners`` here are the planned same-node runs; once the batch's rates are
        measured, `interference_fields` replaces them with what actually overlapped.
        """
        return {
            "lease_id": self.lease_id,
            "node_partition": json.dumps(list(self.hosts)),
            "sharing_mode": self.sharing_mode,
            "co_runners": json.dumps(list(self.co_runners)),
            "start_time": self.start_time,
            "end_time": self.end_time,
            "node_seconds": len(self.hosts) * (self.end_time - self.start_time),
            "phase": self.phase,
        }


def interference_fields(
    records: Sequence[RunRecord], rates: Mapping[str, tuple[float, float]],
) -> dict[str, dict]:
    """Runs-table interference columns for each record, from when the runs actually ran.

    ``rates`` maps run id to its measured (shuffle, disk) bytes/s, as `store.io_rates`
    gives them; runs without one count as zero load. A co-runner is any run on the same
    lease that overlapped in time. Each is weighted by the fraction of this run it
    overlapped, so a co-runner that finished early adds less: L_net sums the shuffle rates
    of all of them (they share a switch), L_node counts and L_disk sums disk rates of those
    on the same nodes. With full overlap this is the design's count and sum.
    """
    fields = {}
    for record in records:
        duration = record.end_time - record.start_time
        co_runners, shuffle, disk = [], {}, {}
        L_node = L_net = L_disk = 0.0
        for other in records:
            if other is record or other.lease_id != record.lease_id or duration <= 0:
                continue
            overlap = (min(record.end_time, other.end_time)
                       - max(record.start_time, other.start_time))
            if overlap <= 0:
                continue
            weight = overlap / duration
            other_shuffle, other_disk = rates.get(other.run_id, (0.0, 0.0))
            co_runners.append(other.run_id)
            shuffle[other.run_id], disk[other.run_id] = other_shuffle, other_disk
            L_net += weight * other_shuffle
            if set(other.hosts) & set(record.hosts):
                L_node += weight
                L_disk += weight * other_disk
        fields[record.run_id] = {
            "co_runners": json.dumps(co_runners),
            "co_runner_shuffle_rate": json.dumps(shuffle),
            "co_runner_disk_rate": json.dumps(disk),
            "L_node": L_node,
            "L_net": L_net,
            "L_disk": L_disk,
        }
    return fields


@dataclass(frozen=True)
class RunSource:
    """What a batch record leaves out and ingestion needs: the run's configuration and job."""

    cfg: Config
    job_id: str
    family: str
    events: Path  # the listener's JSON-lines output
    fields: Mapping[str, object] = field(default_factory=dict)  # e.g. source, phase


def ingest_batch(
    records: Sequence[RunRecord],
    sources: Mapping[str, RunSource],
    target: store.Store,
    id_prefix: str = "",
) -> tuple[list[str], dict[str, str]]:
    """Append a finished batch's successful runs to the store; return (ingested, skipped).

    Each run's row gets the lease bookkeeping of its record and, once every run's I/O
    rates are measured, the interference columns of `interference_fields`. Failed runs
    are skipped, but still count as co-runners of the runs they overlapped, with zero
    measured load. Run ids get ``id_prefix``, which keeps ids unique across leases that
    reuse a plan's names; a run already in the store is skipped, so ingesting twice is
    harmless.
    """
    stored = set(target.load("runs")["run_id"])
    tables, skipped = {}, {}
    for record in records:
        source = sources.get(record.run_id)
        if source is None:
            skipped[record.run_id] = "no configuration for this run"
        elif not record.ok:
            skipped[record.run_id] = f"returncode {record.returncode} {record.note}".strip()
        elif not Path(source.events).exists():
            skipped[record.run_id] = f"no listener events at {source.events}"
        else:
            # Start, end and T come from Spark's own events; the record's clock (the
            # driver machine's) only orders runs against each other for interference.
            fields = {k: v for k, v in record.row_fields().items()
                      if k not in ("start_time", "end_time")}
            events = store.read_events(Path(source.events))
            run_id = id_prefix + record.run_id
            tables[record.run_id] = (*store.ingest_listener(
                events, source.cfg, run_id, source.job_id, source.family,
                **{**fields, **source.fields}), store.memory_rows(events, run_id),
                store.gc_rows(events, run_id))
    if not tables:
        return [], skipped

    runs, stages, tasks, memory, gc = (
        pd.concat([t[i] for t in tables.values()], ignore_index=True) for i in range(5))
    rates = {run_id[len(id_prefix):]: rate for run_id, rate in store.io_rates(runs, stages).items()}
    prefixed = lambda ids: {id_prefix + i: v for i, v in ids.items()}  # noqa: E731
    for run_id, columns in interference_fields(records, rates).items():
        if run_id not in tables:
            continue
        row = runs["run_id"] == id_prefix + run_id
        runs.loc[row, "co_runners"] = json.dumps(
            [id_prefix + i for i in json.loads(columns["co_runners"])])
        for key in ("co_runner_shuffle_rate", "co_runner_disk_rate"):
            runs.loc[row, key] = json.dumps(prefixed(json.loads(columns[key])))
        for key in ("L_node", "L_net", "L_disk"):
            runs.loc[row, key] = columns[key]

    new = ~runs["run_id"].isin(stored)
    for run_id in runs.loc[~new, "run_id"]:
        skipped[run_id[len(id_prefix):]] = "already in the store"
    keep = set(runs.loc[new, "run_id"])
    if keep:
        target.append("runs", runs[new].reset_index(drop=True))
        target.append("stages", stages[stages["run_id"].isin(keep)].reset_index(drop=True))
        target.append("tasks", tasks[tasks["run_id"].isin(keep)].reset_index(drop=True))
        sampled = memory[memory["run_id"].isin(keep)].reset_index(drop=True)
        if len(sampled):  # listeners before December 2026 wrote no samples
            target.append("memory", sampled)
        collections = gc[gc["run_id"].isin(keep)].reset_index(drop=True)
        if len(collections):  # runs without the plugin report none
            target.append("gc", collections)
    return sorted(keep), skipped


def _predecessors(slot: Slot, slots: Sequence[Slot]) -> list[Slot]:
    """Slots planned to finish on any of this slot's nodes before it starts.

    Slots the plan overlaps on a node (node-shared mode) run at the same time instead.
    """
    return [other for other in slots
            if other is not slot and set(other.nodes) & set(slot.nodes)
            and other.end <= slot.start]


def run_batch(
    plan: BatchPlan,
    cluster: Cluster,
    commands: Callable[[Slot, list[str]], RunCommand],
    results_dir: str | Path,
    timeout_factor: float = 3.0,
    deadline: float | None = None,
) -> list[RunRecord]:
    """Run every slot of ``plan`` on ``cluster``, keeping the planned order on each node.

    A slot starts once the slots planned before it on its nodes have finished, so
    partitioned slots run side by side, back-to-back slots in sequence, and node-shared
    slots together. ``commands`` turns a slot and its hosts into a `RunCommand`. Each run
    is limited to ``timeout_factor`` times its predicted P75 duration and to the lease's
    end (``deadline``, defaulting to the cluster's), enforced on the node with `timeout`.
    A failed run is recorded and the batch carries on. Results land in
    ``results_dir/<run_id>``.
    """
    if plan.lease_nodes > len(cluster.hosts):
        raise ValueError(f"plan needs {plan.lease_nodes} nodes, cluster has {len(cluster.hosts)}")
    deadline = deadline if deadline is not None else cluster.deadline
    order = sorted(plan.slots, key=lambda s: (s.start, s.run.run_id))
    finished = {slot.run.run_id: threading.Event() for slot in order}
    records: dict[str, RunRecord] = {}

    def execute(slot: Slot) -> None:
        try:
            for before in _predecessors(slot, order):
                finished[before.run.run_id].wait()
            records[slot.run.run_id] = _execute_slot(
                slot, cluster, commands, Path(results_dir), timeout_factor, deadline)
        finally:
            finished[slot.run.run_id].set()

    with ThreadPoolExecutor(max_workers=max(len(order), 1)) as pool:
        for future in [pool.submit(execute, slot) for slot in order]:
            future.result()
    return [records[slot.run.run_id] for slot in order]


class _SetupTimeout(Exception):
    def __init__(self, seconds: float):
        super().__init__(seconds)
        self.seconds = seconds


def _execute_slot(slot, cluster, commands, results_dir, timeout_factor, deadline) -> RunRecord:
    hosts = [cluster.hosts[i] for i in slot.nodes]
    spec = commands(slot, hosts)

    def remaining(limit: float) -> float:
        if deadline is None:
            return limit
        return min(limit, deadline - time.time() - 300.0)  # leave time to copy results back

    limit = remaining(run_limit(slot.run.hours_p75, timeout_factor))
    record = dict(run_id=slot.run.run_id, job_id=slot.run.job_id, phase=slot.run.phase,
                  lease_id=cluster.lease_id, hosts=tuple(hosts), sharing_mode=slot.mode,
                  co_runners=tuple(slot.co_runners), results=str(results_dir / slot.run.run_id))
    started = time.time()
    if limit <= 0:
        return RunRecord(**record, start_time=started, end_time=started, returncode=None,
                         note="not started: the lease ends too soon")
    returncode, note = None, ""
    try:
        if spec.setup:
            try:
                cluster.run(hosts[0], spec.setup, timeout=remaining(SETUP_SECONDS))
            except subprocess.TimeoutExpired as error:
                raise _SetupTimeout(error.timeout) from error
        limit = remaining(limit)
        if limit <= 0:
            note = "not run: the lease ends too soon after setup"
        else:
            remote = f"timeout {int(limit)} bash -lc {shlex.quote(spec.command)}"
            returncode = cluster.run(hosts[0], remote, check=False,
                                     timeout=limit + 60).returncode
            if returncode == 124:
                returncode, note = None, f"timed out after {limit:.0f} s"
    except _SetupTimeout as error:
        note = f"setup timed out after {error.seconds:.0f} s"
    except subprocess.TimeoutExpired:
        note = f"timed out after {limit:.0f} s"
    except subprocess.CalledProcessError as error:
        returncode, note = error.returncode, "setup failed: " + (error.stderr or "")[-500:]
    ended = time.time()
    try:
        cluster.pull(hosts[0], spec.results, results_dir / slot.run.run_id)
    except subprocess.CalledProcessError as error:
        note = (note + "; " if note else "") + "results not copied: " + (error.stderr or "")[-300:]
    if spec.teardown:
        try:
            done = cluster.run(hosts[0], spec.teardown, check=False, timeout=SETUP_SECONDS)
            failed = f"returncode {done.returncode}" if done.returncode else ""
        except subprocess.TimeoutExpired:
            failed = f"timed out after {SETUP_SECONDS:.0f} s"
        if failed:
            note = (note + "; " if note else "") + f"teardown failed: {failed}"
    return RunRecord(**record, start_time=started, end_time=ended, returncode=returncode,
                     note=note)


# Partition setup scripts.


def partition_hosts(hosts: Sequence[str], sizes: Sequence[int]) -> list[list[str]]:
    """Split a lease's hosts into disjoint groups, each running its own Spark cluster."""
    if sum(sizes) > len(hosts):
        raise ValueError(f"partitions need {sum(sizes)} hosts, lease has {len(hosts)}")
    groups, cursor = [], 0
    for size in sizes:
        groups.append(list(hosts[cursor:cursor + size]))
        cursor += size
    return groups


def spark_partition_script(
    hosts: Sequence[str],
    spark_home: str = SPARK_HOME,
    extra_conf: dict[str, str] | None = None,
    worker_cores: int | None = None,
    worker_memory_mib: int | None = None,
) -> str:
    """Start a fresh standalone Spark 3.5 cluster on one partition, with AQE off (decision 5).

    Run on the first host, which is the master; it also runs a worker so the partition has
    len(hosts) workers, matching the machine count the run is recorded with. Spark daemons
    left on these hosts by an earlier run are stopped and the page cache dropped first, so
    each run starts as a back-to-back run should. ``worker_cores`` and ``worker_memory_mib``
    cap what each worker offers: with cores = e x c_e, every worker hosts exactly e
    executors. The listener writes each application's events to SPARK_EVENTS_DIR on the
    host that runs the driver, unless the run sets spark.tcpp.output itself.

    The driver runs on the first host and advertises it by address: by default it
    advertises its hostname, which the other hosts cannot resolve, so every executor
    there dies at start-up and the run silently uses one machine.
    """
    master, conf = hosts[0], {
        "spark.master": f"spark://{hosts[0]}:7077",
        "spark.driver.host": hosts[0],
        "spark.sql.adaptive.enabled": "false",
        "spark.executor.processTreeMetrics.enabled": "true",
        "spark.executor.metrics.pollingInterval": "1s",
        # The listener's memory samples come with heartbeats, every 10 s by default.
        "spark.executor.heartbeatInterval": "2s",
        "spark.extraListeners": "org.apache.spark.tcpp.TcppListener",
        # Reports executors' garbage collections to the listener, for M_base; the same jar.
        "spark.plugins": "org.apache.spark.tcpp.TcppPlugin",
        "spark.tcpp.output": SPARK_EVENTS_DIR,
        **(extra_conf or {}),
    }
    limits = ""
    if worker_cores:
        limits += f" -c {worker_cores}"
    if worker_memory_mib:
        limits += f" -m {worker_memory_mib}m"
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    lines += [
        f"ssh {host} '{spark_home}/sbin/stop-worker.sh; {spark_home}/sbin/stop-master.sh; "
        "sudo sync; echo 3 | sudo tee /proc/sys/vm/drop_caches' >/dev/null 2>&1 || true"
        for host in hosts
    ]
    lines += [
        f"cat > {spark_home}/conf/spark-defaults.conf <<'CONF'",
        *(f"{key} {value}" for key, value in conf.items()),
        "CONF",
        f"{spark_home}/sbin/start-master.sh -h {master}",
    ]
    lines += [
        f"ssh {host} {spark_home}/sbin/start-worker.sh spark://{master}:7077{limits}"
        for host in hosts
    ]
    return "\n".join(lines) + "\n"


def spark_teardown_script(hosts: Sequence[str], spark_home: str = SPARK_HOME) -> str:
    """Run on the first host after a run: stop the partition's workers, then its master.

    A worker left running reconnects to any master later started at the same address. On
    the smoke lease, one-machine runs on the 8-machine clusters' head got that cluster's
    idle workers, so they ran on 3-4 machines alongside other runs.
    """
    lines = ["#!/usr/bin/env bash"]
    lines += [f"ssh {host} {spark_home}/sbin/stop-worker.sh >/dev/null 2>&1 || true"
              for host in hosts]
    lines.append(f"{spark_home}/sbin/stop-master.sh >/dev/null 2>&1 || true")
    return "\n".join(lines) + "\n"


def between_runs_script(hosts: Sequence[str], spark_home: str = SPARK_HOME) -> str:
    """Back-to-back isolation: drop the page cache and restart executors for fresh JVMs."""
    master = hosts[0]
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    for host in hosts:
        lines.append(f"ssh {host} 'sudo sync && echo 3 | sudo tee /proc/sys/vm/drop_caches'")
        lines.append(f"ssh {host} {spark_home}/sbin/stop-worker.sh")
        lines.append(f"ssh {host} {spark_home}/sbin/start-worker.sh spark://{master}:7077")
    return "\n".join(lines) + "\n"


def node_shared_command(command: str, cores: str, memory_bytes: int, name: str) -> str:
    """Pin a Phase A run to cores and memory with a transient cgroup scope."""
    return (f"sudo systemd-run --scope --unit=tcpp-{name} -p AllowedCPUs={cores} "
            f"-p MemoryMax={memory_bytes} {command}")


def gpu_visible_devices(indices: Sequence[int]) -> str:
    """GPU nodes are shared by whole GPUs."""
    return "CUDA_VISIBLE_DEVICES=" + ",".join(str(i) for i in indices)


# Calibration: first use of a node type.


def calibration_script(peer: str | None) -> str:
    """Measure the physical quantities the model reads. Without a peer, skip the network.

    The peer must be running an iperf3 server (`iperf3_server_command`). A disk or network
    test that fails prints ``disk_error=`` or ``net_error=`` with the start of its error
    output instead, so one failed tool leaves the other measurements usable.
    """
    fio = (f"fio --name=tcpp --filename=$HOME/tcpp-fio.tmp --rw=write --bs=1M --size=4G "
           f"--direct=1 --ioengine=libaio --runtime={CALIBRATION_FIO_SECONDS} --time_based "
           "--output-format=terse --terse-version=3 --output=$HOME/tcpp-fio.out")
    lines = [
        "#!/usr/bin/env bash",
        "set -uo pipefail",
        'echo "cores=$(nproc)"',
        "echo \"memory_kib=$(awk '/MemTotal/ {print $2}' /proc/meminfo)\"",
        f"if {fio} 2>$HOME/tcpp-fio.err; then",
        "  awk -F';' 'NF > 48 {print \"disk_write_kib_s=\" $48}' $HOME/tcpp-fio.out",
        "else",
        "  echo \"disk_error=$(cat $HOME/tcpp-fio.err $HOME/tcpp-fio.out 2>/dev/null "
        "| head -c 300 | tr '\\n' ' ')\"",
        "fi",
        "rm -f $HOME/tcpp-fio.tmp $HOME/tcpp-fio.out $HOME/tcpp-fio.err",
    ]
    if peer is not None:
        lines += [
            f"if iperf3 -c {peer} -t {CALIBRATION_IPERF_SECONDS} -J > $HOME/tcpp-iperf.json; then",
            "  python3 -c \"import json,sys; d=json.load(open(sys.argv[1])); "
            "print('net_bits_s=%d' % d['end']['sum_received']['bits_per_second'])\" "
            "$HOME/tcpp-iperf.json",
            "else",
            "  echo \"net_error=$(head -c 300 $HOME/tcpp-iperf.json | tr '\\n' ' ')\"",
            "fi",
            "rm -f $HOME/tcpp-iperf.json",
        ]
    return "\n".join(lines) + "\n"


def iperf3_server_command() -> str:
    """A one-shot iperf3 server in the background: it exits after serving one test."""
    return "iperf3 -s -1 -D"


@dataclass(frozen=True)
class Calibration:
    """Measured machine quantities. A None bandwidth was not measured; ``errors`` says why."""

    cores: int
    memory_bytes: float
    disk_bytes_s: float | None
    net_bytes_s: float | None = None
    errors: str = ""


def parse_calibration(output: str) -> Calibration:
    values = dict(line.split("=", 1) for line in output.splitlines() if "=" in line)
    disk, net = values.get("disk_write_kib_s", "").strip(), values.get("net_bits_s")
    errors = "; ".join(f"{key}: {values[key].strip()}" for key in ("disk_error", "net_error")
                       if key in values)
    return Calibration(
        cores=int(values["cores"]),
        memory_bytes=float(values["memory_kib"]) * 1024.0,
        disk_bytes_s=float(disk) * 1024.0 if disk else None,
        net_bytes_s=float(net) / 8.0 if net is not None else None,
        errors=errors,
    )


def machine_from_calibration(name: str, result: Calibration, gpus: int = 0,
                             rate: float | None = None) -> Machine:
    if result.disk_bytes_s is None:
        raise ValueError(f"{name} has no disk bandwidth ({result.errors or 'not measured'})")
    if result.net_bytes_s is None:
        raise ValueError(f"{name} has no network bandwidth: calibrate with two or more nodes")
    return Machine(name, result.cores, result.memory_bytes, result.disk_bytes_s,
                   result.net_bytes_s, rate if rate is not None else su_rate(gpus))


def default_executor_layout(machine: Machine, c_e: int = 4) -> dict[str, float]:
    """Executors per machine and memory per executor, leaving 4 GiB for the OS and daemons."""
    e = max(machine.cores // c_e, 1)
    return {"e": e, "c_e": c_e, "M_e": max((machine.memory - 4 * GiB) / e, 512 * MiB)}


def gpu_counts(gpus_per_node: int) -> list[int]:
    """GPU counts within one machine to measure: powers of two from 2, and the full node."""
    counts, n = [], 2
    while n < gpus_per_node:
        counts.append(n)
        n *= 2
    return counts + [gpus_per_node] if gpus_per_node >= 2 else counts


def allreduce_command(gpus: int, nnodes: int = 1, node_rank: int = 0, master: str | None = None,
                      size: int = ALLREDUCE_BYTES, repo: str = REMOTE_REPO) -> str:
    """torchrun the all-reduce benchmark (`_allreduce_main`) with ``gpus`` GPUs on this node."""
    rendezvous = f"--master_port={ALLREDUCE_PORT}"
    if nnodes > 1:
        rendezvous = (f"--nnodes={nnodes} --node_rank={node_rank} --master_addr={master} "
                      f"--master_port={ALLREDUCE_PORT}")
    return (f'cd {repo} && export PATH="$HOME/.local/bin:$PATH" && uv run --extra gpu python -m '
            f"torch.distributed.run --nproc_per_node={gpus} {rendezvous} "
            f"-m tcpp.design.chameleon allreduce --bytes {int(size)}")


def parse_allreduce(output: str) -> tuple[tuple[int, int], float]:
    """((n_g, m), bus bandwidth) from the benchmark's JSON line on rank 0."""
    line = next(text for text in reversed(output.splitlines()) if text.startswith("{"))
    result = json.loads(line)
    return (int(result["n_g"]), int(result["m"])), float(result["bus_bandwidth"])


@dataclass
class NodeTypeCalibration:
    """Everything measured on first use of a node type. ``bus`` keys are (n_g, m)."""

    node_type: str
    machine: Calibration
    gpus: int
    bus: dict[tuple[int, int], float]
    measured_at: str

    def to_machine(self, rate: float | None = None) -> Machine:
        return machine_from_calibration(self.node_type, self.machine, self.gpus, rate)

    def interconnect(self) -> Interconnect | None:
        return Interconnect.from_measurements(self.bus) if self.bus else None

    def complete_for(self, hosts: int) -> bool:
        """Whether a cluster of ``hosts`` nodes could add nothing to this calibration."""
        if self.machine.disk_bytes_s is None:
            return False
        if hosts < 2:
            return True
        across = not self.gpus or any(m > 1 for _, m in self.bus)
        return self.machine.net_bytes_s is not None and across

    def to_json(self) -> dict:
        return {"node_type": self.node_type, "machine": vars(self.machine), "gpus": self.gpus,
                "bus": {f"{n_g},{m}": value for (n_g, m), value in self.bus.items()},
                "measured_at": self.measured_at}

    @classmethod
    def from_json(cls, data: Mapping) -> NodeTypeCalibration:
        bus = {tuple(int(x) for x in key.split(",")): float(value)
               for key, value in data["bus"].items()}
        return cls(data["node_type"], Calibration(**data["machine"]), int(data["gpus"]), bus,
                   data["measured_at"])


def load_calibrations(path: str | Path) -> dict[str, NodeTypeCalibration]:
    path = Path(path)
    if not path.exists():
        return {}
    return {k: NodeTypeCalibration.from_json(v) for k, v in json.loads(path.read_text()).items()}


def save_calibration(path: str | Path, calibration: NodeTypeCalibration) -> None:
    path = Path(path)
    stored = {k: v.to_json() for k, v in load_calibrations(path).items()}
    stored[calibration.node_type] = calibration.to_json()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stored, indent=2, sort_keys=True))


def measure_machine(cluster: Cluster) -> Calibration:
    """Cores, memory and disk on the head; network from the head to a second node if any."""
    peer = cluster.hosts[1] if len(cluster.hosts) > 1 else None
    if peer is not None:
        cluster.run(peer, iperf3_server_command())
    output = cluster.run(cluster.head, f"bash -c {shlex.quote(calibration_script(peer))}").stdout
    return parse_calibration(output)


def measure_interconnect(cluster: Cluster, gpus_per_node: int) -> dict[tuple[int, int], float]:
    """B_ic at each GPU count within the head, then across the first two nodes."""
    bus = dict(parse_allreduce(cluster.run(cluster.head, allreduce_command(n)).stdout)
               for n in gpu_counts(gpus_per_node))
    if len(cluster.hosts) > 1 and gpus_per_node >= 1:
        pair = cluster.hosts[:2]
        with ThreadPoolExecutor(max_workers=2) as pool:
            runs = [pool.submit(cluster.run, host,
                                allreduce_command(gpus_per_node, 2, rank, cluster.head))
                    for rank, host in enumerate(pair)]
            key, value = parse_allreduce(runs[0].result().stdout)
            runs[1].result()
        bus[key] = value
    return bus


def calibrate(cluster: Cluster, cache: str | Path | None = None,
              force: bool = False) -> NodeTypeCalibration:
    """Measure the node type on first use and cache it; later calls return the cached record.

    A record made on one node lacks network and cross-machine numbers, so it is measured
    again once a cluster of two or more nodes of the type is available.
    """
    cached = load_calibrations(cache).get(cluster.node_type) if cache else None
    if cached is not None and not force and cached.complete_for(len(cluster.hosts)):
        return cached
    listed = cluster.run(cluster.head, "nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true")
    gpus = int(listed.stdout.strip() or 0)
    calibration = NodeTypeCalibration(
        node_type=cluster.node_type,
        machine=measure_machine(cluster),
        gpus=gpus,
        bus=measure_interconnect(cluster, gpus) if gpus else {},
        measured_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    if cache:
        save_calibration(cache, calibration)
    return calibration


# One batch, end to end.


@dataclass
class BatchResult:
    records: list[RunRecord]
    calibration: NodeTypeCalibration | None
    su: float
    lease_id: str
    calibration_error: str = ""


def execute_batch(
    plan: BatchPlan,
    commands: Callable[[Slot, list[str]], RunCommand],
    *,
    name: str,
    repo: str | Path,
    results_dir: str | Path,
    key_name: str,
    key_file: str,
    site: str = "CHI@UC",
    gpus: int = 0,
    spark: bool = False,
    dcgm: bool = False,
    listener_jar: str | Path | None = None,
    image: str | None = None,
    floating_ip: str | None = None,
    budget: Budget | None = None,
    calibration_cache: str | Path | None = None,
    runner: Runner = subprocess.run,
) -> BatchResult:
    """Provision, prepare, calibrate, run the plan, and release the lease whatever happens.

    The lease lasts the plan's makespan plus SETUP_HOURS. Split plans longer than a lease
    with `packing.split_lease` first. With a ``budget``, the batch is refused if its
    planned SUs exceed what is available, and the SUs actually used are charged at release.
    ``spark``, ``dcgm`` and ``listener_jar`` go to `prepare_nodes`; a missing listener jar
    is reported, and the Spark tarball fetched, before the lease is created.
    """
    hours = plan.makespan + SETUP_HOURS
    rate = plan.rate
    planned = plan.lease_nodes * hours * rate
    if budget is not None and not budget.can_issue(planned):
        raise ValueError(f"batch needs about {planned:.1f} SU, only {budget.available:.1f} left")
    node_setup_script(gpus > 0, spark, dcgm)  # reject bad options before spending SUs
    if spark:
        spark_inputs(repo, listener_jar)  # fetches Spark here, before the lease starts
    cluster = provision(name, plan.node_type, plan.lease_nodes, hours, key_name=key_name,
                        key_file=key_file, site=site, gpus=gpus, image=image,
                        floating_ip=floating_ip, rate=rate, runner=runner)
    try:
        prepare_nodes(cluster, repo, gpu=gpus > 0, spark=spark, dcgm=dcgm,
                      listener_jar=listener_jar)
        calibration, calibration_error = None, ""
        if calibration_cache:
            try:
                calibration = calibrate(cluster, calibration_cache)
            except (subprocess.SubprocessError, ValueError, StopIteration) as error:
                calibration_error = str(error)  # the runs do not depend on it
        records = run_batch(plan, cluster, commands, results_dir)
    finally:
        su = cluster.release(budget)
    return BatchResult(records, calibration, su, cluster.lease_id, calibration_error)


# Run on a node by `allreduce_command`.


def _allreduce_main(size: int) -> None:
    import os

    import torch
    import torch.distributed as dist

    from tcpp.collect.gpu_metrics import time_allreduce

    dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    seconds = time_allreduce(size // 4)
    world, local = dist.get_world_size(), int(os.environ["LOCAL_WORLD_SIZE"])
    if dist.get_rank() == 0:
        bus = 2.0 * (world - 1) / world * size / seconds
        print(json.dumps({"n_g": local, "m": world // local, "bytes": size,
                          "seconds": seconds, "bus_bandwidth": bus}), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="tcpp node-side helpers")
    commands = parser.add_subparsers(dest="command", required=True)
    allreduce = commands.add_parser("allreduce", help="time one all-reduce; print B_ic as JSON")
    allreduce.add_argument("--bytes", type=int, default=ALLREDUCE_BYTES)
    arguments = parser.parse_args()
    _allreduce_main(arguments.bytes)
