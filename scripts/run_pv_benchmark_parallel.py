"""Run the historical PV/BESS benchmark with one worker pool across all farms."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from graphlib import TopologicalSorter
import json
import multiprocessing
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bess_pv_trading.parallel import configure_worker_threads
from scripts import run_pv_benchmark as benchmark

POINT = "prepare_point"
MEMBERS = "prepare_ensemble"
_worker_folder = None


def read_json(path):
    return json.loads(path.read_text())


def validate_study(root, fresh, resume):
    """Match the native preflight, the existing run and the pilot before any replay writes."""
    path = root / "preflight.json"
    state = root / "study.json"
    if state.exists() and not resume:
        raise FileExistsError("Pass --resume to continue the existing historical benchmark")
    if state.exists() and (not path.exists() or read_json(state)["identity"] != fresh["identity"]):
        raise ValueError("Historical study identity differs from the current preflight")
    if path.exists() and read_json(path) != fresh:
        raise ValueError("Historical preflight differs from the current inputs or implementation")
    if not state.exists() and any(root.glob("farm_*/runs/*")):
        raise ValueError("Existing trajectories lack their study manifest")
    pilot = root.parent / "pilot"
    pilot_preflight = read_json(pilot / "preflight.json")
    archive = read_json(pilot / "archive_reconciliation.json")
    audit = read_json(pilot / "report/audit.json")
    if (archive["status"] != "passed" or archive["protocol"] != fresh["protocol"]
            or pilot_preflight["protocol"] != fresh["protocol"] or audit["status"] != "passed"
            or audit["identity"] != pilot_preflight["identity"]):
        raise ValueError("The completed July pilot and archive reconciliation must match the historical protocol")


def job_graph(farms, cases):
    """Only a frozen book or ensemble forecast adds a dependency beyond farm point inputs."""
    graph = {}
    for farm in farms:
        graph[farm, POINT] = ()
        graph[farm, MEMBERS] = ((farm, POINT),)
    for case in cases:
        for farm in farms:
            needs = [(farm, POINT)]
            if case.frozen_book:
                needs.append((farm, benchmark.SOURCE))
            if case.auction_pv.startswith("ensemble") or case.controller.startswith("ensemble"):
                needs.append((farm, MEMBERS))
            graph[farm, case.name] = needs
    return graph


def dispatch(graph, workers, submit, priority, update):
    """Submit ready jobs up to the shared limit. Release dependencies only after success."""
    order = TopologicalSorter(graph)
    order.prepare()
    ready, active = [], {}
    while order.is_active():
        ready.extend(order.get_ready())
        ready.sort(key=priority)
        while ready and len(active) < workers:
            job = ready.pop(0)
            active[submit(job)] = job
        update(active.values())
        finished, _ = wait(active, return_when=FIRST_COMPLETED)
        for future in finished:
            job = active.pop(future)
            try:
                future.result()
            except Exception as exc:
                raise RuntimeError(f"Failed farm {job[0]}, {job[1]}") from exc
            order.done(job)
            print(f"farm_{job[0]}: finished {job[1]}", flush=True)


def run_job(folder, task, config, case, identity, resume):
    global _worker_folder
    if folder != _worker_folder:
        benchmark.read_cache.cache_clear()
        _worker_folder = folder
    if task == POINT:
        point = folder / "point.pkl"
        benchmark.cached(point, identity, lambda: benchmark.prepare_farm(config["farm_id"], config, point, folder))
    elif task == MEMBERS:
        benchmark.cached(folder / "ensemble.pkl", identity, lambda: benchmark.prepare_members(folder, config))
    else:
        benchmark.run_case(folder, case, benchmark.case_config(config, case), resume)


def run_pool(root, cases, configs, workers, identity, resume, update):
    graph = job_graph(configs, cases)
    case_by_name = {case.name: case for case in cases}
    audited, partial = set(), set()
    for farm, name in graph:
        if name not in case_by_name:
            continue
        folder = root / f"farm_{farm}/runs" / name / "json"
        if (folder / "benchmark_audit.json").is_file():
            audited.add((farm, name))
        elif (folder / "checkpoint.json").is_file():
            partial.add((farm, name))
    print(f"Found {len(audited)} audit receipts and {len(partial)} partial checkpoints", flush=True)

    def priority(job):
        task = job[1]
        if task == POINT or job in partial:
            return 0
        if task in (benchmark.SOURCE, MEMBERS):
            return 1
        return 2 if job in audited else 3

    pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=benchmark.initialize_worker)
    def submit(job):
        farm, name = job
        return pool.submit(run_job, root / f"farm_{farm}", name, configs[farm], case_by_name.get(name),
                           identity, resume)
    try:
        dispatch(graph, workers, submit, priority, update)
    except BaseException:
        benchmark.stop_workers(pool)
        raise
    else:
        pool.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True, help="Maximum concurrent jobs across all farms")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/research/pv_literature_benchmark.yaml")
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "bess_pv_trading")
    parser.add_argument("--ensemble", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/pv_literature_benchmark")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.scope = "historical"
    configure_worker_threads(1, False)
    settings, configs, archive, cases = benchmark.study_recipe(args)
    root = args.output.resolve() / args.scope
    with benchmark.batch_lock(root):
        # Use the fingerprinted native preflight verbatim, including its source and data hashes.
        with TemporaryDirectory(prefix="pv_benchmark_preflight_") as tmp:
            benchmark.main(["preflight", "--scope", args.scope, "--config", str(args.config),
                            "--data-root", str(args.data_root), "--ensemble", str(archive), "--output", tmp])
            fresh = read_json(Path(tmp) / args.scope / "preflight.json")
        validate_study(root, fresh, args.resume)
        identity = fresh["identity"]
        if not (root / "preflight.json").exists():
            benchmark._atomic_json(root / "preflight.json", fresh)
        state = root / "study.json"
        benchmark._atomic_json(state, {"identity": identity, "status": "running"})
        execution = dict(identity=identity, workers=args.workers, solver_threads=settings["solver_threads"],
                         host=socket.gethostname(), pid=os.getpid(),
                         started_at=datetime.now(timezone.utc).isoformat(),
                         launcher_sha256=benchmark.file_sha256(Path(__file__)))

        def record(status, active=(), **extra):
            benchmark._atomic_json(root / "parallel_execution.json", dict(
                execution, status=status, active=[{"farm": f, "task": n} for f, n in active],
                updated_at=datetime.now(timezone.utc).isoformat(), **extra))

        try:
            record("preparing")
            base = next(iter(configs.values()))
            period = settings[args.scope]
            market = root / "market.pkl"
            database = Path(base["_project_root"]) / base["xbid"]["database"]
            benchmark.cached(market, identity, lambda: benchmark._write_pickle(market,
                benchmark.XbidMarket.from_database(database, period["start"], period["end"], base["xbid"]["seeds"][0])))
            print(f"Starting {args.workers} workers across {len(configs)} farms, "
                  f"{settings['solver_threads']} solver threads per trajectory", flush=True)
            run_pool(root, cases, configs, args.workers, identity, args.resume, lambda jobs: record("running", jobs))
            record("reporting")
            benchmark.report(root, settings, configs, cases)
            benchmark._atomic_json(state, {"identity": identity, "status": "complete"})
        except BaseException as exc:
            record("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
            raise
        record("complete")


if __name__ == "__main__":
    main()
