from copy import deepcopy
from types import SimpleNamespace

import pandas as pd
import pytest

from bess_pv_trading.simulation.continuous import ContinuousAuction, ContinuousReplay
from bess_pv_trading.simulation.events import Event, EventKind
from scripts.resume_xbid_tracker_prefix import compatible_configs, remap_events, validate_book


def calendars():
    start = pd.Timestamp("2026-07-09 21:45", tz="UTC")
    midnight = start + pd.Timedelta(minutes=15)
    products = (start.isoformat(), midnight.isoformat(), (midnight+pd.Timedelta(minutes=15)).isoformat())
    grid = SimpleNamespace(interval_ids=products, ends=[pd.Timestamp("2026-07-15 22:00", tz="UTC")])
    def make(offset, last_day):
        auc = ContinuousAuction("2026-07-09", SimpleNamespace(auction="IDA3"))
        events = [Event(start-pd.Timedelta(hours=1), EventKind.AUCTION_SUBMISSION, 2, auc),
                  Event(start, EventKind.PHYSICAL_CONTROL, offset, 0),
                  Event(midnight, EventKind.OBSERVATION_AVAILABLE, offset+1, 0),
                  Event(midnight, EventKind.PHYSICAL_CONTROL, offset+3, 1),
                  Event(midnight, EventKind.SETTLEMENT, offset+2, 0)]
        return SimpleNamespace(grid=grid, days=("2026-07-09","2026-07-10",last_day), events=events,
            day_for_product=dict(zip(products, ("2026-07-09","2026-07-10","2026-07-10"))),
            _event_key=ContinuousReplay._event_key)
    old, new = make(250, "2026-07-31"), make(120, "2026-07-15")
    trace=[]
    for e in old.events:
        day=e.payload.delivery_day if isinstance(e.payload, ContinuousAuction) else old.day_for_product[products[e.payload]]
        trace.append(dict(sequence=e.sequence, kind=e.kind.name, at=e.at.isoformat(), delivery_day=day))
    return old, new, {"event_trace":trace, "event_cursor":old._event_key(old.events[-1]), "state":{"timestamp":midnight.isoformat()}}


def test_event_migration_rekeys_entire_midnight_trace_and_keeps_native_semantic_order():
    source, target, saved = calendars()
    proof=remap_events(saved, source, target)
    assert proof["source_cursor"][-1]==252 and proof["target_cursor"][-1]==122
    assert [r["sequence"] for r in saved["event_trace"]]==[2,120,121,123,122]
    assert saved["event_cursor"]==target._event_key(target.events[-1])
    source, target, saved=calendars()
    target.events[3]=Event(target.events[3].at, EventKind.PHYSICAL_CONTROL, 123, 2)
    with pytest.raises(ValueError, match="Economic event prefix"):
        remap_events(saved,source,target)
    source, target, saved=calendars()
    target.days=("2026-07-09","2026-07-10")
    with pytest.raises(ValueError,match="final scored day"):
        remap_events(saved,source,target)


def test_no_discard_of_binding_or_advisory_exposure():
    _, target, _ = calendars()
    day = "2026-07-31"
    books = dict.fromkeys(target.days, {})
    s = {k:dict(books, **{day:{}}) for k in ("submitted","known","plan_snapshots")}
    s.update({k:{} for k in ("records","pending","control_plan","initial_expectations","initial_revenues")})
    s.update({k:[] for k in ("accepted_trades","solves","projections","publications","forecast_inputs")})
    s["xbid"]={k:[] for k in ("requests","fills","provisional","decisions")}
    prior=deepcopy(s)
    validate_book(s,target,[])
    assert day not in s["submitted"]
    prior["known"][day]=["DA"]
    with pytest.raises(ValueError,match="Active or missing"):
        validate_book(prior,target,[])
    s["xbid"]["decisions"]=[dict(current_interval_id=target.grid.interval_ids[0],horizon_end_utc="2026-07-16T00:15:00Z")]
    with pytest.raises(ValueError, match="unscored product"):
        validate_book(s,target,[])


def test_period_change_is_the_only_config_change():
    old={"continuous_optimization":{"start_date":"2026-07-01","end_date":"2026-07-31","context_end_date":"2026-07-31",
        "run_id":"old", "terminal_soc_scope":"each_delivery_day","ida3_next_day_horizon":False},
        "xbid":{"adviser_policy":"tracker_lot_milp","horizon_minutes":180}}
    new=deepcopy(old)
    new["continuous_optimization"].update(run_id="new",end_date="2026-07-15",context_end_date="2026-07-15")
    compatible_configs(old,new)
    new["xbid"]["horizon_minutes"]=120
    with pytest.raises(ValueError, match="changed outside"):
        compatible_configs(old,new)
