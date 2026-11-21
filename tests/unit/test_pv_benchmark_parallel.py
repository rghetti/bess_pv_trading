from concurrent.futures import ThreadPoolExecutor
import json
from threading import Barrier, Lock

import pytest

from bess_pv_trading.simulation.literature_benchmark import BenchmarkCase, SOURCE
from scripts.run_pv_benchmark_parallel import MEMBERS, POINT, dispatch, job_graph, validate_study


def test_worker_cap_and_farm_local_dependencies():
    strategies = [BenchmarkCase(SOURCE), BenchmarkCase("point_adviser"), BenchmarkCase(
        "fixed_members", controller="ensemble_members", frozen_book=True)]
    graph = job_graph((1, 910), strategies)
    assert graph[1, "point_adviser"] == [(1, POINT)]
    assert set(graph[910, "fixed_members"]) == {(910, POINT), (910, MEMBERS), (910, SOURCE)}
    gate = Barrier(2, timeout=5)
    lock = Lock()
    completed, snapshots = set(), []

    def execute(job):
        if job[1] == POINT:
            gate.wait()
        with lock:
            assert job not in completed
            assert completed.issuperset(graph[job])
            completed.add(job)

    with ThreadPoolExecutor(max_workers=2) as pool:
        dispatch(graph, 2, lambda job: pool.submit(execute, job), lambda job: 0,
                 lambda active: snapshots.append(tuple(active)))
    assert set(snapshots[0]) == {(1, POINT), (910, POINT)}
    assert max(map(len, snapshots)) == 2
    assert completed == set(graph)


def test_failed_source_never_releases_its_dependent():
    submitted = []
    def fail(job):
        submitted.append(job)
        raise ValueError("invalid source receipt")

    source = (910, SOURCE)
    with ThreadPoolExecutor(max_workers=1) as pool, pytest.raises(RuntimeError, match=SOURCE):
        dispatch({source: (), (910, "fixed_rt1"): (source,)}, 1, lambda job: pool.submit(fail, job),
                 lambda job: 0, lambda active: None)
    assert submitted == [source]


def test_handoff_requires_matching_inputs_state_and_completed_pilot(tmp_path):
    root = tmp_path / "historical"
    root.mkdir()
    pilot = tmp_path / "pilot"
    (pilot / "report").mkdir(parents=True)
    fresh = {"identity": "historical-identity", "protocol": "shared"}
    (root / "preflight.json").write_text(json.dumps(fresh))
    (root / "study.json").write_text(json.dumps(dict(identity=fresh["identity"], status="running")))
    (pilot / "preflight.json").write_text(json.dumps(dict(identity="pilot-identity", protocol="shared")))
    archive = pilot / "archive_reconciliation.json"
    archive.write_text(json.dumps(dict(protocol="shared", status="passed")))
    (pilot / "report/audit.json").write_text(json.dumps(dict(identity="pilot-identity", status="passed")))
    validate_study(root, fresh, resume=True)
    with pytest.raises(FileExistsError, match="resume"):
        validate_study(root, fresh, resume=False)
    with pytest.raises(ValueError, match="identity"):
        validate_study(root, dict(fresh, identity="changed"), resume=True)
    with pytest.raises(ValueError, match="preflight"):
        validate_study(root, dict(fresh, workers=12), resume=True)
    archive.write_text(json.dumps(dict(protocol="wrong-pilot", status="passed")))
    with pytest.raises(ValueError, match="pilot"):
        validate_study(root, fresh, resume=True)
