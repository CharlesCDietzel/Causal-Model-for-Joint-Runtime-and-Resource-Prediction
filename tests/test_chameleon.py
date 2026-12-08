"""Provisioning, the batch runner and calibration, against stand-ins for python-chi and SSH."""

import hashlib
import json
import subprocess
import sys
import threading
import time
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

from tcpp.design import chameleon
from tcpp.design.packing import BatchPlan, Budget, RunRequest, Slot

HEAD, WORKER, FIP = "10.0.0.1", "10.0.0.2", "192.5.86.166"


class FakeShell:
    """Stands in for subprocess.run. ``respond(argv)`` returns (returncode, stdout)."""

    def __init__(self, respond=None):
        self.calls = []
        self.lock = threading.Lock()
        self.respond = respond or (lambda argv: (0, ""))

    def __call__(self, argv, capture_output=True, text=True, check=False, timeout=None):
        with self.lock:
            self.calls.append(argv)
        code, out = self.respond(argv)
        if check and code:
            raise subprocess.CalledProcessError(code, argv, out, "failed")
        return subprocess.CompletedProcess(argv, code, out, "")

    def commands(self, host=None):
        """Remote commands run over ssh, optionally on one host only (the head is the FIP)."""
        address = FIP if host == HEAD else host
        return [argv[-1] for argv in self.calls
                if argv[0] == "ssh" and (host is None or argv[-2] == f"cc@{address}")]


def cluster(shell, hosts=(HEAD, WORKER), **changes):
    base = dict(name="t", node_type="gpu_v100", rate=2.0, floating_ip=FIP, hosts=list(hosts),
                key_file="/k", known_hosts="/kh", runner=shell)
    return chameleon.Cluster(**{**base, **changes})


# Cluster transport.


def test_head_is_reached_directly_and_workers_through_it():
    c = cluster(FakeShell())
    head, worker = c.ssh_command(HEAD), c.ssh_command(WORKER)
    assert head[-1] == f"cc@{FIP}" and not any("ProxyCommand" in a for a in head)
    assert worker[-1] == f"cc@{WORKER}"
    proxy = next(a for a in worker if a.startswith("ProxyCommand="))
    assert f"cc@{FIP}" in proxy and "-W %h:%p" in proxy and "-i /k" in proxy
    assert "UserKnownHostsFile=/kh" in head  # never ~/.ssh/known_hosts: floating IPs get reused


def test_files_are_copied_over_the_same_transport(tmp_path):
    shell = FakeShell()
    c = cluster(shell)
    c.push(tmp_path, "~/tcpp", excludes=[".venv"])
    c.pull(WORKER, "/remote/out", tmp_path / "back")
    to_head, to_worker, back = shell.calls
    assert to_head[0] == "rsync" and "--exclude=.venv" in to_head
    assert to_head[-1] == f"cc@{FIP}:~/tcpp" and to_worker[-1] == f"cc@{WORKER}:~/tcpp"
    assert "ProxyCommand" in back[back.index("-e") + 1]
    assert back[-2] == f"cc@{WORKER}:/remote/out/" and (tmp_path / "back").is_dir()


def test_nodes_trust_the_head_key_and_each_other():
    shell = FakeShell(lambda argv: (0, "ssh-ed25519 AAAA cc@head\n"))
    cluster(shell).connect_nodes()
    for host in (HEAD, WORKER):
        trust = next(c for c in shell.commands(host) if "authorized_keys" in c)
        assert "ssh-ed25519 AAAA cc@head" in trust
        assert "--zone=trusted" in trust and f"{HEAD} {WORKER}" in trust
        assert "IdentityFile ~/.ssh/id_cluster" in trust  # any node can start a partition
    copy = shell.commands(HEAD)[-1]
    assert copy.startswith("scp") and f"{WORKER}:.ssh/" in copy


def test_a_timed_out_delete_counts_once_the_lease_is_gone(fake_cloud, monkeypatch):
    attempts = []

    class Flaky:
        id = "lease-9"

        def delete(self):
            attempts.append(1)
            raise RuntimeError("504 Gateway Time-out")

    gone = {"value": False}

    def get_lease(lease_id):
        if gone["value"]:
            raise ValueError(f"Lease not found maching {lease_id}")
        return object()

    fake_cloud["module"].lease.get_lease = get_lease
    monkeypatch.setattr(chameleon.time, "sleep", lambda s: gone.update(value=True))
    chameleon.release_lease(Flaky())  # retried once, then found gone
    assert len(attempts) == 2
    with pytest.raises(RuntimeError, match="504"):
        gone["value"] = False
        monkeypatch.setattr(chameleon.time, "sleep", lambda s: None)
        chameleon.release_lease(Flaky(), attempts=2)


def test_release_charges_the_budget_once(fake_cloud):
    budget = Budget(total=1250.0)
    lease = fake_cloud["module"].lease.Lease("x")
    c = cluster(FakeShell(), lease=lease, started=time.time() - 1800)
    su = c.release(budget)
    assert su == pytest.approx(2 * 0.5 * 2.0, rel=1e-3) and fake_cloud["deleted"]
    assert c.release(budget) == su and budget.log == [("lease-1", su)]


# Provisioning.


@pytest.fixture
def fake_cloud(monkeypatch):
    state = {"servers": [], "deleted": False, "status": "ACTIVE", "statuses": [],
             "server_deletes": []}

    class Lease:
        def __init__(self, name, duration=None):
            self.name, self.id, self.duration = name, "lease-1", duration
            self.node_reservations = [{"id": "res-1"}]

        def add_node_reservation(self, amount=None, node_type=None):
            state["reserved"] = (amount, node_type)

        def submit(self, wait_for_active=True, idempotent=False):
            state["lease"] = self

        def delete(self):  # like python-chi, which clears the id
            state["deleted"] = True
            self.id = None

    class Server:
        def __init__(self, name, reservation_id=None, image_name=None, key_name=None):
            self.name, self.reservation_id = name, reservation_id
            self.image_name, self.key_name = image_name, key_name
            state["servers"].append(self)
            fixed = f"10.0.0.{len(state['servers'])}"
            self.addresses = {"sharednet1": [{"addr": fixed, "OS-EXT-IPS:type": "fixed"}]}

        def submit(self, wait_for_active=True, show=None, idempotent=False):
            pass

        def wait(self, show=None):
            self.hypervisor_hostname = "node-a"
            self._status = state["statuses"].pop(0) if state["statuses"] else state["status"]

        @property
        def status(self):
            return getattr(self, "_status", state["status"])

        def delete(self, idempotent=False, delete_ips=True):
            state["server_deletes"].append((self.name, delete_ips))

        def associate_floating_ip(self, fip=None):
            state["fip"] = (self.name, fip)
            self.addresses["sharednet1"].append(
                {"addr": fip or "192.5.86.200", "OS-EXT-IPS:type": "floating"})

    module = types.ModuleType("chi")
    module.use_site = lambda site: state.setdefault("site", site)
    module.context = types.SimpleNamespace(version=None)
    module.lease = types.SimpleNamespace(Lease=Lease)
    module.server = types.SimpleNamespace(Server=Server)
    monkeypatch.setitem(sys.modules, "chi", module)
    state["module"] = module
    return state


def provision(shell, **changes):
    args = dict(name="b1", node_type="gpu_v100", nodes=2, hours=2.0, key_name="id_rsa_chameleon",
                key_file="/k", gpus=4, runner=shell)
    return chameleon.provision(**{**args, **changes})


def test_provision_launches_one_server_per_node(fake_cloud):
    shell = FakeShell()
    c = provision(shell, floating_ip=FIP)
    assert fake_cloud["site"] == "CHI@UC" and fake_cloud["reserved"] == (2, "gpu_v100")
    servers = fake_cloud["servers"]
    assert [s.name for s in servers] == ["b1-0", "b1-1"]
    assert {s.reservation_id for s in servers} == {"res-1"}
    assert {s.image_name for s in servers} == {chameleon.GPU_IMAGE}
    assert fake_cloud["fip"] == ("b1-0", FIP)
    assert c.hosts == [HEAD, WORKER] and c.floating_ip == FIP and c.rate == 2.0
    assert c.lease_id == "lease-1" and c.hours == 2.0 and not fake_cloud["deleted"]
    assert any("firewall-cmd" in cmd and "--permanent" in cmd  # survives a reload
               for cmd in shell.commands(WORKER))


def test_provision_allocates_an_address_when_none_is_given(fake_cloud):
    c = provision(FakeShell(), gpus=0)
    assert c.floating_ip == "192.5.86.200" and c.rate == 1.0
    assert {s.image_name for s in fake_cloud["servers"]} == {chameleon.CPU_IMAGE}


def test_failed_server_releases_the_lease(fake_cloud):
    fake_cloud["status"] = "ERROR"
    with pytest.raises(RuntimeError, match="ERROR after 3 launches"):
        provision(FakeShell(), nodes=1, retry_wait=0)
    assert fake_cloud["deleted"]
    assert len(fake_cloud["servers"]) == 3  # the first launch and two relaunches


def test_a_server_in_error_is_relaunched_keeping_the_floating_ip(fake_cloud):
    fake_cloud["statuses"] = ["ERROR"]  # the first launch fails, then all succeed
    c = provision(FakeShell(), nodes=2, retry_wait=0, floating_ip=FIP)
    assert [s.name for s in fake_cloud["servers"]] == ["b1-0", "b1-1", "b1-0-retry1"]
    assert fake_cloud["server_deletes"] == [("b1-0", False)]  # delete_ips=False
    assert fake_cloud["fip"] == ("b1-0-retry1", FIP) and len(c.hosts) == 2
    assert not fake_cloud["deleted"]


def attachable(fake_cloud, running=("b1-0",)):
    """A lease made beforehand, ending in 3 hours, with ``running`` servers already up."""
    from datetime import UTC, datetime, timedelta

    module = fake_cloud["module"]
    made = module.lease.Lease("held")
    made.end_date = (datetime.now(UTC) + timedelta(hours=3)).replace(tzinfo=None)
    module.lease.get_lease = lambda ref: made
    up = {}
    for name in running:
        server = module.server.Server(name, reservation_id="res-1")
        server.associate_floating_ip(FIP)
        up[name] = server
    fake_cloud["servers"].clear()

    module.server.list_servers = lambda: list(up.values())
    return made


def test_relaunched_servers_are_reused_under_their_retry_names(fake_cloud):
    attachable(fake_cloud, running=("b1-0", "b1-1-retry1"))
    provision(FakeShell(), gpus=0, lease_id="held")
    assert fake_cloud["servers"] == []  # nothing launched: b1-1 runs as b1-1-retry1


def test_an_attached_lease_reuses_its_servers_and_is_kept(fake_cloud):
    attachable(fake_cloud)
    c = provision(FakeShell(), gpus=0, lease_id="held")
    assert "reserved" not in fake_cloud  # no new lease
    assert [s.name for s in fake_cloud["servers"]] == ["b1-1"]  # only the missing server
    assert c.floating_ip == FIP and c.hours == pytest.approx(3.0, abs=0.01)
    c.release()
    assert not fake_cloud["deleted"] and c.attached


def test_a_failure_on_an_attached_lease_does_not_delete_it(fake_cloud):
    attachable(fake_cloud, running=())
    with pytest.raises(TimeoutError):
        provision(FailingSsh(), gpus=0, lease_id="held", ssh_timeout=0)
    assert not fake_cloud["deleted"]


def test_a_slow_build_is_waited_for_through_python_chis_timeout():
    class Slow:
        name, calls = "s", 0

        def wait(self, show=None):
            Slow.calls += 1
            if Slow.calls < 3:
                raise RuntimeError("Timeout waiting for server to reach ACTIVE status")

    chameleon.wait_for_server(Slow(), waits=3)
    assert Slow.calls == 3
    Slow.calls = 0
    with pytest.raises(RuntimeError, match="Timeout"):
        chameleon.wait_for_server(Slow(), waits=2)


def test_lease_ends_are_read_as_utc_whatever_python_chi_returns():
    from datetime import UTC, datetime

    expected = datetime(2026, 12, 9, 5, 59, tzinfo=UTC)
    for end in (datetime(2026, 12, 9, 5, 59), "2026-12-09T05:59:00.000000",
                "2026-12-09 05:59"):
        assert chameleon.lease_end(types.SimpleNamespace(end_date=end)) == expected


class FailingSsh(FakeShell):
    def __call__(self, argv, **kwargs):
        self.calls.append(argv)
        return subprocess.CompletedProcess(argv, 255, "", "ssh: connect to host 192.5.86.166 "
                                           "port 22: No route to host\n")


def test_unreachable_nodes_release_the_lease_and_say_why(fake_cloud):
    with pytest.raises(TimeoutError, match="No route to host") as caught:
        provision(FailingSsh(), ssh_timeout=0)
    assert fake_cloud["deleted"]
    assert "servers: b1-0 on node-a, b1-1 on node-a" in caught.value.__notes__


def test_dcgm_is_installed_only_when_asked():
    gpu, cpu = chameleon.node_setup_script(True), chameleon.node_setup_script(False)
    assert "datacenter-gpu-manager" not in gpu and "uv sync --extra gpu" in gpu
    assert "datacenter-gpu-manager" not in cpu and "uv sync\n" in cpu
    dcgm = chameleon.node_setup_script(True, dcgm=True)
    assert "datacenter-gpu-manager-4-proprietary-cuda12" in dcgm and "nvidia-dcgm" in dcgm
    assert dcgm.index("apt-get update") < dcgm.index("apt-get install")
    with pytest.raises(ValueError, match="GPU node"):
        chameleon.node_setup_script(False, dcgm=True)


def test_spark_setup_checks_the_tarball_and_adds_the_listener():
    script = chameleon.node_setup_script(False, spark=True)
    assert chameleon.JAVA_PACKAGE in script and chameleon.SPARK_SHA512 in script
    assert script.index("sha512sum -c") < script.index("tar -xzf")
    assert f"cp ~/tcpp-listener.jar {chameleon.SPARK_HOME}/jars/" in script
    assert "openjdk" not in chameleon.node_setup_script(False)
    assert all(f" {package}" in script for package in chameleon.KIT_PACKAGES)


def test_setup_scripts_are_valid_bash():
    for script in (chameleon.node_setup_script(True, spark=True, dcgm=True),
                   chameleon.spark_distribute_script([WORKER]),
                   chameleon.spark_distribute_script([])):
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)


def test_the_head_checks_spark_and_copies_it_to_workers():
    script = chameleon.spark_distribute_script([WORKER, "10.0.0.3"])
    assert "curl" not in script and chameleon.SPARK_URL not in script  # uploaded, not fetched
    assert script.index("sha512sum -c") < script.index("scp")
    assert f"scp -q $HOME/spark.tgz {WORKER}:spark.tgz &" in script and "wait" in script


def fake_spark(tmp_path, monkeypatch) -> Path:
    """A stand-in tarball, with the pinned hash set to its own."""
    tarball = tmp_path / "spark.tgz"
    tarball.write_bytes(b"not really spark")
    monkeypatch.setattr(chameleon, "SPARK_SHA512", hashlib.sha512(b"not really spark").hexdigest())
    return tarball


def test_spark_is_fetched_once_here_and_checked(tmp_path, monkeypatch):
    source = fake_spark(tmp_path, monkeypatch)
    cache = tmp_path / "cache" / "spark.tgz"
    assert chameleon.fetch_spark(cache, url=source.as_uri()) == cache
    assert cache.read_bytes() == source.read_bytes()
    assert chameleon.fetch_spark(cache, url="file:///nowhere") == cache  # cached: no fetch
    cache.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-512"):
        chameleon.fetch_spark(cache)


def test_spark_nodes_need_the_built_listener(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="sbt package"):
        chameleon.prepare_nodes(cluster(FakeShell()), tmp_path, gpu=False, spark=True)
    jar = tmp_path / chameleon.LISTENER_JAR
    jar.parent.mkdir(parents=True)
    with zipfile.ZipFile(jar, "w") as archive:  # a build from before the plugin
        archive.writestr(chameleon.LISTENER_CLASSES[0], b"")
    with pytest.raises(ValueError, match="TcppPlugin.class"):
        chameleon.prepare_nodes(cluster(FakeShell()), tmp_path, gpu=False, spark=True)
    with zipfile.ZipFile(jar, "w") as archive:
        for name in chameleon.LISTENER_CLASSES:
            archive.writestr(name, b"")
    # Spark must be here already: a lease never waits on the Apache archive.
    with pytest.raises(FileNotFoundError, match="fetch_spark"):
        chameleon.prepare_nodes(cluster(FakeShell()), tmp_path, gpu=False, spark=True,
                                spark_tarball=tmp_path / "missing.tgz")
    tarball = fake_spark(tmp_path, monkeypatch)
    shell = FakeShell()
    chameleon.prepare_nodes(cluster(shell), tmp_path, gpu=False, spark=True,
                            spark_tarball=tarball)
    copied = [argv[-1] for argv in shell.calls if argv[0] == "rsync" and str(jar) in argv]
    assert copied == [f"cc@{FIP}:~/tcpp-listener.jar", f"cc@{WORKER}:~/tcpp-listener.jar"]
    uploaded = [argv[-1] for argv in shell.calls if argv[0] == "rsync" and str(tarball) in argv]
    assert uploaded == [f"cc@{FIP}:~/spark.tgz"]  # to the head only
    head = shell.commands(HEAD)
    assert f"scp -q $HOME/spark.tgz {WORKER}:spark.tgz" in head[0]
    assert not any(chameleon.SPARK_URL in c for c in head + shell.commands(WORKER))


def test_spark_partitions_send_listener_events_to_a_known_place():
    script = chameleon.spark_partition_script(["a", "b"])
    assert f"spark.tcpp.output {chameleon.SPARK_EVENTS_DIR}" in script


# The batch runner.


def slot(run_id, nodes, start, end, mode="partitioned"):
    return Slot(RunRequest(run_id, "job", len(nodes), 0.01, "gpu_v100"), start, end, nodes, mode)


def timed_shell(log, durations=None, codes=None):
    def respond(argv):
        if argv[0] == "ssh" and "run " in argv[-1]:
            run_id = argv[-1].split("run ")[1].split("'")[0].split()[0]
            log[run_id] = [time.time()]
            time.sleep((durations or {}).get(run_id, 0.05))
            log[run_id].append(time.time())
            return (codes or {}).get(run_id, 0), ""
        return 0, ""
    return FakeShell(respond)


def commands(s, hosts):
    return chameleon.RunCommand(f"run {s.run.run_id}", f"/out/{s.run.run_id}")


def test_runs_keep_planned_order_per_node_and_overlap_across_nodes(tmp_path):
    log = {}
    plan = BatchPlan("gpu_v100", 2, 2.0, [
        slot("a", (0,), 0.0, 1.0), slot("b", (1,), 0.0, 1.0),
        slot("c", (0,), 1.0, 2.0, "back_to_back"),
    ])
    records = chameleon.run_batch(plan, cluster(timed_shell(log)), commands, tmp_path)
    assert [r.run_id for r in records] == ["a", "b", "c"] and all(r.ok for r in records)
    assert log["c"][0] >= log["a"][1]  # c reuses a's node, so it waits
    assert log["b"][0] < log["a"][1]  # b is on another node, so it overlaps a
    assert records[0].hosts == (HEAD,) and records[1].hosts == (WORKER,)
    assert records[2].sharing_mode == "back_to_back"


def test_node_shared_runs_go_together(tmp_path):
    log = {}
    plan = BatchPlan("gpu_v100", 1, 2.0, [
        slot("a", (0,), 0.0, 1.0, "node_shared"), slot("b", (0,), 0.5, 1.5, "node_shared"),
    ])
    chameleon.run_batch(plan, cluster(timed_shell(log), hosts=[HEAD]), commands, tmp_path)
    assert log["b"][0] < log["a"][1]


def test_a_failed_run_is_recorded_and_the_batch_continues(tmp_path):
    log = {}
    plan = BatchPlan("gpu_v100", 1, 2.0, [slot("a", (0,), 0.0, 1.0), slot("b", (0,), 1.0, 2.0)])
    shell = timed_shell(log, codes={"a": 1, "b": 124})
    first, second = chameleon.run_batch(plan, cluster(shell, hosts=[HEAD]), commands, tmp_path)
    assert first.returncode == 1 and not first.ok and "b" in log
    assert second.returncode is None and "timed out" in second.note


def test_runs_are_capped_on_the_node_and_skipped_near_the_lease_end(tmp_path):
    log = {}
    plan = BatchPlan("gpu_v100", 1, 2.0, [slot("a", (0,), 0.0, 1.0)])
    shell = timed_shell(log)
    chameleon.run_batch(plan, cluster(shell, hosts=[HEAD]), commands, tmp_path)
    # 3 x 0.01 h is 108 s, under the floor: Spark start-up alone is most of a short run.
    assert shell.commands(HEAD)[0].startswith(f"timeout {chameleon.MIN_RUN_SECONDS:.0f} bash -lc")
    late = chameleon.run_batch(plan, cluster(FakeShell(), hosts=[HEAD]), commands, tmp_path,
                               deadline=time.time() + 60)
    assert late[0].returncode is None and "too soon" in late[0].note


class SlowSetup(FakeShell):
    """Setup runs out of time; records each ssh command's timeout."""

    def __call__(self, argv, capture_output=True, text=True, check=False, timeout=None):
        with self.lock:
            self.calls.append(argv)
            self.timeouts = getattr(self, "timeouts", []) + [(argv[-1], timeout)]
        if argv[-1] == "SETUP":
            raise subprocess.TimeoutExpired(argv, timeout)
        return subprocess.CompletedProcess(argv, 0, "", "")


def test_setup_has_its_own_time_and_teardown_always_runs(tmp_path):
    plan = BatchPlan("gpu_v100", 1, 2.0, [slot("a", (0,), 0.0, 1.0)])

    def with_setup(s, hosts):
        return chameleon.RunCommand(f"run {s.run.run_id}", "/out", setup="SETUP",
                                    teardown="TEARDOWN")

    shell = SlowSetup()
    (record,) = chameleon.run_batch(plan, cluster(shell, hosts=[HEAD]), with_setup, tmp_path)
    timeouts = dict(shell.timeouts)
    assert timeouts["SETUP"] == chameleon.SETUP_SECONDS  # not the run's 5 minutes
    assert record.returncode is None and record.note.startswith("setup timed out after 600 s")
    assert not any(c.startswith("timeout ") for c in shell.commands(HEAD))  # never started
    assert shell.commands(HEAD)[-1] == "TEARDOWN"  # even so, the cluster is stopped

    failing = FakeShell(lambda argv: (1, "") if argv[-1] == "TEARDOWN" else (0, ""))
    (record,) = chameleon.run_batch(plan, cluster(failing, hosts=[HEAD]), with_setup, tmp_path)
    assert record.ok and record.note == "teardown failed: returncode 1"  # the run still counts


def test_teardown_stops_every_worker_then_the_master():
    script = chameleon.spark_teardown_script(["a", "b"])
    assert script.count("stop-worker.sh") == 2 and "ssh b " in script
    assert script.index("stop-worker.sh") < script.index("stop-master.sh")
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)


def test_records_fill_the_runs_table(tmp_path):
    plan = BatchPlan("gpu_v100", 2, 2.0, [slot("a", (0, 1), 0.0, 1.0)])
    c = cluster(timed_shell({}), lease=types.SimpleNamespace(id="lease-9"))
    (record,) = chameleon.run_batch(plan, c, commands, tmp_path)
    fields = record.row_fields()
    assert fields["lease_id"] == "lease-9"
    assert json.loads(fields["node_partition"]) == [HEAD, WORKER]
    assert fields["node_seconds"] == pytest.approx(2 * (record.end_time - record.start_time))
    assert record.results == str(tmp_path / "a")


def record(run_id, hosts, start, end, lease="lease-1"):
    return chameleon.RunRecord(run_id, "job", "B", lease, tuple(hosts), "partitioned", (),
                               start, end, 0, "")


def test_interference_follows_actual_overlap_and_nodes():
    a = record("a", ["n0"], 0.0, 100.0)
    b = record("b", ["n0"], 50.0, 150.0)   # same node, half of a
    c = record("c", ["n1"], 0.0, 100.0)    # other node, all of a
    d = record("d", ["n0"], 100.0, 200.0)  # starts as a ends
    e = record("e", ["n0"], 0.0, 100.0, lease="lease-2")
    rates = {"b": (10.0, 20.0), "c": (30.0, 40.0), "d": (1e9, 1e9), "e": (1e9, 1e9)}
    fields = chameleon.interference_fields([a, b, c, d, e], rates)
    assert json.loads(fields["a"]["co_runners"]) == ["b", "c"]
    assert json.loads(fields["a"]["co_runner_disk_rate"]) == {"b": 20.0, "c": 40.0}
    assert fields["a"]["L_node"] == pytest.approx(0.5)
    assert fields["a"]["L_net"] == pytest.approx(0.5 * 10.0 + 30.0)
    assert fields["a"]["L_disk"] == pytest.approx(0.5 * 20.0)
    assert fields["e"]["L_node"] == 0.0 and json.loads(fields["e"]["co_runners"]) == []


FIXTURES = Path(__file__).parent / "fixtures"


def test_a_batch_is_ingested_with_lease_and_interference_columns(tmp_path):
    from tcpp.collect import store
    from tcpp.model import Config, GiB
    from tcpp.simulate import DEFAULT_MACHINE

    cfg = Config(s=1e8, m=1, machine=DEFAULT_MACHINE, M_e=2 * GiB, c_e=4)
    records = [record("a", ["n0"], 0.0, 100.0), record("b", ["n0"], 50.0, 150.0),
               chameleon.RunRecord("c", "job", "B", "lease-1", ("n1",), "partitioned", (),
                                   0.0, 100.0, 1, "", "OutOfMemoryError")]
    events = {"a": "spark_events_2000000.jsonl", "b": "spark_events_4000000.jsonl",
              "c": "spark_events_2000000.jsonl"}
    sources = {run_id: chameleon.RunSource(cfg, "job", "f", FIXTURES / name,
                                           {"source": store.EVALUATION} if run_id == "b" else {})
               for run_id, name in events.items()}
    target = store.Store(tmp_path)
    ingested, skipped = chameleon.ingest_batch(records, sources, target, id_prefix="L1-")
    assert ingested == ["L1-a", "L1-b"]
    assert skipped == {"c": "returncode 1 OutOfMemoryError"}

    runs = target.load("runs").set_index("run_id")
    a = runs.loc["L1-a"]
    assert a["lease_id"] == "lease-1" and a["phase"] == "B" and a["source"] == store.PROFILING
    # T comes from Spark's events; node-seconds from the slot the lease paid for.
    assert a["T"] < 100.0 and a["node_seconds"] == pytest.approx(100.0)
    # b overlapped half of a on the same node; c, though failed, overlapped all of a.
    assert json.loads(a["co_runners"]) == ["L1-b", "L1-c"]
    assert a["L_node"] == pytest.approx(0.5)
    rates = store.io_rates(target.load("runs"), target.load("stages"))
    assert a["L_disk"] == pytest.approx(0.5 * rates["L1-b"][1]) and a["L_disk"] > 0
    assert set(target.load("stages")["run_id"]) == {"L1-a", "L1-b"}
    assert store.training_runs(target.load("runs"))["run_id"].tolist() == ["L1-a"]

    # A second ingestion adds nothing.
    again, skipped = chameleon.ingest_batch(records, sources, target, id_prefix="L1-")
    assert again == [] and skipped["a"] == "already in the store"
    assert len(target.load("runs")) == 2 and len(target.load("tasks")) == len(
        target.load("tasks").drop_duplicates(["run_id", "task_id"]))


def test_a_batch_brings_its_memory_samples(tmp_path):
    from tcpp.collect import store
    from tcpp.model import Config, GiB
    from tcpp.simulate import DEFAULT_MACHINE

    cfg = Config(s=1e8, m=1, machine=DEFAULT_MACHINE, M_e=2 * GiB, e=2, c_e=4)
    records = [record("new", ["n0"], 0.0, 100.0), record("old", ["n1"], 0.0, 100.0)]
    sources = {"new": chameleon.RunSource(cfg, "sort", "f",
                                          FIXTURES / "memory_local_cluster.jsonl"),
               "old": chameleon.RunSource(cfg, "sort", "f",
                                          FIXTURES / "spark_events_2000000.jsonl")}
    target = store.Store(tmp_path)
    chameleon.ingest_batch(records, sources, target, id_prefix="L-")
    memory = target.load("memory")
    assert set(memory["run_id"]) == {"L-new"}  # the old listener wrote no samples
    runs = target.load("runs").set_index("run_id")
    assert runs.loc["L-new", "M_total"] > 0 and np.isnan(runs.loc["L-old", "M_total"])


def test_a_batch_brings_the_plugins_collections(tmp_path):
    from tcpp.collect import store
    from tcpp.model import Config, GiB, MiB
    from tcpp.simulate import DEFAULT_MACHINE

    # The local-cluster run, with collections as the plugin reports them appended.
    collections = [{"event": "gc", "time": 1_796_620_045_000, "executor_id": "0", "host": "h",
                    "collector": "G1 Old Generation", "action": store.FULL_GC,
                    "cause": "System.gc()", "probe": probe, "duration_ms": 30,
                    "heap_before": 2.0 * GiB, "heap_after": after, "heap_committed": GiB,
                    "old_after": after, "execution": 0, "storage": 0, "non_heap": 80 * MiB}
                   for probe, after in (("start", 50 * MiB), ("idle", 200 * MiB))]
    events = tmp_path / "events.jsonl"
    events.write_text((FIXTURES / "memory_local_cluster.jsonl").read_text()
                      + "".join(json.dumps(c) + "\n" for c in collections))
    cfg = Config(s=1e8, m=1, machine=DEFAULT_MACHINE, M_e=2 * GiB, e=2, c_e=4)
    records = [record("new", ["n0"], 0.0, 100.0), record("old", ["n1"], 0.0, 100.0)]
    sources = {"new": chameleon.RunSource(cfg, "sort", "f", events),
               "old": chameleon.RunSource(cfg, "sort", "f",
                                          FIXTURES / "memory_local_cluster.jsonl")}
    target = store.Store(tmp_path / "store")
    chameleon.ingest_batch(records, sources, target, id_prefix="L-")
    gc = target.load("gc")
    assert gc["run_id"].tolist() == ["L-new", "L-new"]  # no plugin, no collections
    runs = target.load("runs").set_index("run_id")
    assert runs.loc["L-new", "M_base"] == 200 * MiB and runs.loc["L-new", "M_jvm"] == 50 * MiB
    assert np.isnan(runs.loc["L-old", "M_base"])


def test_a_plan_larger_than_the_cluster_is_refused(tmp_path):
    plan = BatchPlan("gpu_v100", 4, 2.0, [slot("a", (0, 1, 2, 3), 0.0, 1.0)])
    with pytest.raises(ValueError, match="needs 4 nodes"):
        chameleon.run_batch(plan, cluster(FakeShell()), commands, tmp_path)


# Calibration.


MACHINE = "cores=80\nmemory_kib=131072000\ndisk_write_kib_s=512000\n"


def calibration_shell():
    def respond(argv):
        command = argv[-1] if argv[0] == "ssh" else ""
        if "nvidia-smi -L" in command:
            return 0, "4\n"
        if "fio" in command:
            net = "net_bits_s=10000000000\n" if "iperf3 -c" in command else ""
            return 0, MACHINE + net
        if "allreduce" in command:
            if "--node_rank=1" in command:
                return 0, ""
            n = int(command.split("--nproc_per_node=")[1].split()[0])
            m = 2 if "--nnodes=2" in command else 1
            return 0, "noise\n" + json.dumps({"n_g": n, "m": m, "bus_bandwidth": n * 1e10 / m})
        return 0, ""
    return FakeShell(respond)


def test_gpu_counts_cover_powers_of_two_and_the_full_node():
    assert chameleon.gpu_counts(4) == [2, 4]
    assert chameleon.gpu_counts(8) == [2, 4, 8]
    assert chameleon.gpu_counts(6) == [2, 4, 6]
    assert chameleon.gpu_counts(1) == []


def test_calibration_measures_machine_and_interconnect(tmp_path):
    shell = calibration_shell()
    cache = tmp_path / "calibration.json"
    result = chameleon.calibrate(cluster(shell), cache)
    assert result.machine.cores == 80 and result.machine.net_bytes_s == 1.25e9
    assert result.gpus == 4 and result.bus == {(2, 1): 2e10, (4, 1): 4e10, (4, 2): 2e10}
    assert result.interconnect().bandwidth(4, 1) == 4e10
    worker = shell.commands(WORKER)
    assert worker[0] == "iperf3 -s -1 -D" and any("--node_rank=1" in c for c in worker)
    assert result.to_machine().net_bw == 1.25e9


def test_calibration_is_cached_per_node_type(tmp_path):
    cache = tmp_path / "calibration.json"
    chameleon.calibrate(cluster(calibration_shell()), cache)
    again = FakeShell()
    cached = chameleon.calibrate(cluster(again), cache)
    assert again.calls == [] and cached.bus[(4, 2)] == 2e10


def test_one_node_calibration_is_redone_on_a_larger_cluster(tmp_path):
    cache = tmp_path / "calibration.json"
    single = chameleon.calibrate(cluster(calibration_shell(), hosts=[HEAD]), cache)
    assert single.machine.net_bytes_s is None and (4, 2) not in single.bus
    assert not single.complete_for(2) and single.complete_for(1)
    with pytest.raises(ValueError, match="two or more nodes"):
        single.to_machine()
    redone = chameleon.calibrate(cluster(calibration_shell()), cache)
    assert (4, 2) in redone.bus and redone.machine.net_bytes_s is not None


def test_calibration_script_skips_the_network_without_a_peer():
    assert "iperf3" not in chameleon.calibration_script(None)
    assert "iperf3 -c 10.0.0.2" in chameleon.calibration_script("10.0.0.2")


# One batch, end to end.


def test_execute_batch_releases_the_lease_when_setup_fails(fake_cloud, tmp_path):
    shell = FakeShell(lambda argv: (1, "") if "apt-get" in argv[-1] else (0, "key"))
    plan = BatchPlan("gpu_v100", 2, 2.0, [slot("a", (0, 1), 0.0, 1.0)])
    budget = Budget(total=1250.0)
    with pytest.raises(subprocess.CalledProcessError):
        chameleon.execute_batch(plan, commands, name="b1", repo=tmp_path, results_dir=tmp_path,
                                key_name="k", key_file="/k", gpus=4, budget=budget,
                                runner=shell)
    assert fake_cloud["deleted"] and budget.log[0][0] == "lease-1"


def test_execute_batch_checks_the_listener_before_leasing(fake_cloud, tmp_path):
    plan = BatchPlan("compute_cascadelake_r", 2, 1.0, [slot("a", (0, 1), 0.0, 1.0)])
    with pytest.raises(FileNotFoundError, match="sbt package"):
        chameleon.execute_batch(plan, commands, name="b1", repo=tmp_path, results_dir=tmp_path,
                                key_name="k", key_file="/k", spark=True)
    assert "lease" not in fake_cloud


def test_execute_batch_refuses_a_batch_over_budget(fake_cloud, tmp_path):
    plan = BatchPlan("gpu_v100", 16, 2.0, [slot("a", tuple(range(16)), 0.0, 48.0)])
    with pytest.raises(ValueError, match="SU"):
        chameleon.execute_batch(plan, commands, name="b1", repo=tmp_path, results_dir=tmp_path,
                                key_name="k", key_file="/k", budget=Budget(total=1250.0))
    assert "lease" not in fake_cloud


def test_execute_batch_runs_the_plan(fake_cloud, tmp_path):
    log = {}
    plan = BatchPlan("gpu_v100", 2, 2.0, [slot("a", (0,), 0.0, 1.0), slot("b", (1,), 0.0, 1.0)])
    result = chameleon.execute_batch(plan, commands, name="b1", repo=tmp_path,
                                     results_dir=tmp_path / "out", key_name="k", key_file="/k",
                                     gpus=4, floating_ip=FIP, runner=timed_shell(log))
    assert [r.run_id for r in result.records] == ["a", "b"] and set(log) == {"a", "b"}
    assert fake_cloud["deleted"] and result.lease_id == "lease-1" and result.su >= 0.0
    assert fake_cloud["lease"].duration.total_seconds() == pytest.approx(
        (1.0 + chameleon.SETUP_HOURS) * 3600)


def test_allreduce_command_passes_an_integer_size():
    command = chameleon.allreduce_command(4)
    assert command.endswith(f"--bytes {512 * 2**20}") and "--nproc_per_node=4" in command
    across = chameleon.allreduce_command(4, nnodes=2, node_rank=1, master=HEAD)
    assert f"--nnodes=2 --node_rank=1 --master_addr={HEAD}" in across


# Lessons from the first real batch: fio failed during calibration, and the error hid why.


def test_remote_failures_show_the_host_and_remote_output():
    shell = FakeShell(lambda argv: (1, "partial output"))
    c = cluster(shell)
    with pytest.raises(chameleon.RemoteCommandError) as caught:
        c.run(WORKER, "fio --name=tcpp\nmore lines")
    message = str(caught.value)
    assert f"on {WORKER}" in message and "fio --name=tcpp" in message
    assert "partial output" in message and "more lines" not in message
    assert isinstance(caught.value, subprocess.CalledProcessError)


def test_a_failed_disk_test_leaves_the_calibration_incomplete():
    output = "cores=80\nmemory_kib=131072000\ndisk_error=fio: error=Invalid argument \n"
    result = chameleon.parse_calibration(output)
    assert result.disk_bytes_s is None and "Invalid argument" in result.errors
    record = chameleon.NodeTypeCalibration("gpu_v100", result, 4, {(2, 1): 4e10}, "now")
    assert not record.complete_for(1)  # measured again on the next lease
    with pytest.raises(ValueError, match="no disk bandwidth"):
        record.to_machine()
    again = chameleon.NodeTypeCalibration.from_json(json.loads(json.dumps(record.to_json())))
    assert again.machine.errors == result.errors and again.bus == {(2, 1): 4e10}


def test_calibration_script_reports_tool_failures_instead_of_stopping():
    script = chameleon.calibration_script("10.0.0.2")
    assert "set -e" not in script and "disk_error=" in script and "net_error=" in script


def test_a_failed_calibration_does_not_stop_the_runs(fake_cloud, tmp_path):
    log = {}

    def respond(argv):
        if argv[0] == "ssh" and "tcpp-fio.tmp" in argv[-1]:  # the benchmark, not apt
            return 1, ""
        if argv[0] == "ssh" and "nvidia-smi -L" in argv[-1]:
            return 0, "4\n"
        return timed_shell(log).respond(argv)

    plan = BatchPlan("gpu_v100", 1, 2.0, [slot("a", (0,), 0.0, 1.0)])
    result = chameleon.execute_batch(plan, commands, name="b1", repo=tmp_path,
                                     results_dir=tmp_path / "out", key_name="k", key_file="/k",
                                     gpus=4, floating_ip=FIP, runner=FakeShell(respond),
                                     calibration_cache=tmp_path / "cal.json")
    assert result.calibration is None and "exit 1" in result.calibration_error
    assert [r.run_id for r in result.records] == ["a"] and "a" in log
    assert fake_cloud["deleted"]


def test_each_lease_gets_its_own_known_hosts_file(tmp_path, monkeypatch):
    monkeypatch.setattr(chameleon.Path, "home", lambda: tmp_path)
    (tmp_path / ".ssh").mkdir()
    lease = types.SimpleNamespace(id="lease-1")
    lease.delete = lambda: setattr(lease, "id", None)  # python-chi clears the id on delete
    first = cluster(FakeShell(), known_hosts=None, lease=lease)
    second = cluster(FakeShell(), known_hosts=None, lease=types.SimpleNamespace(id="lease-2"))
    assert first.known_hosts_file != second.known_hosts_file
    assert f"UserKnownHostsFile={first.known_hosts_file}" in first.ssh_command(HEAD)
    first.known_hosts_file.write_text("192.5.86.166 ssh-ed25519 OLDKEY\n")
    path = first.known_hosts_file
    first.release()
    assert not path.exists() and first.lease_id == "lease-1"
