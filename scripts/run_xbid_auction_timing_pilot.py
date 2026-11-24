"""Compare auction-first and XBID-first event ordering for a matched monthly replay."""
import argparse
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
import json

import run_xbid_imbalance_dp_pilot as pilot
from run_da_ida1_xbid_2026 import file_sha256
from run_xbid_annual_benchmark import GATES, study_config
from bess_pv_trading.simulation.events import EventKind
from bess_pv_trading.simulation.continuous import _atomic_json


@dataclass(frozen=True, order=True)
class TimedEvent:
    """Keep event kinds unchanged while ordering coincident control before submission."""
    at: object
    priority: float
    sequence: int
    kind: EventKind = field(compare=False)
    payload: object = field(compare=False)


class XbidFirstReplay(pilot.MatchedDPReplay):
    """Advance only coincident physical-control events ahead of auction submissions."""

    def _events(self):
        events = super()._events()
        submissions = {event.at for event in events if event.kind == EventKind.AUCTION_SUBMISSION}
        ordered = [TimedEvent(event.at,
                    2.5 if event.kind == EventKind.PHYSICAL_CONTROL and event.at in submissions else float(event.kind),
                    event.sequence, event.kind, event.payload) for event in events]
        return sorted(ordered)

    @staticmethod
    def _event_key(event):
        return [event.at.isoformat(), event.priority, event.sequence]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--cache-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--month', required=True)
    parser.add_argument('--farm', type=int, default=910)
    parser.add_argument('--ordering', choices=['auction_first', 'xbid_first'], required=True)
    args = parser.parse_args()
    receipt = json.loads((args.cache_root / args.month / 'preflight.json').read_text())
    cache = receipt['caches']['enhanced']
    if file_sha256(Path(cache['path'])) != cache['sha256']:
        raise ValueError('Input cache checksum mismatch')
    config = deepcopy(study_config(args.data_root.resolve(), args.farm))
    config['continuous_optimization'].update(start_date=receipt['days'][0], end_date=receipt['days'][-1],
                                              context_end_date=receipt['days'][-1])
    config['solver']['threads'] = 1
    config['gme_oracle_experiment']['participating_auctions'] = GATES
    config['auction_steps']['policy'] = 'stepped'
    config['xbid'].update(remainder_of_delivery_day=True, cross_midnight_minutes=60,
                          terminal_soc_policy='midnight_in_trading_window')
    config['realtime_mpc']['terminal_inventory_penalty_eur_per_mwh'] = 150.
    config['imbalance_dp_pilot'].update(required_reduction_fraction=.30,
        auction_timing_order=args.ordering, timing_script_sha256=file_sha256(Path(__file__)))
    if args.ordering == 'xbid_first':
        pilot.MatchedDPReplay = XbidFirstReplay
    args.output.mkdir(parents=True, exist_ok=True)
    totals, daily = pilot.run_policy('profit_dp', config, args.output,
        {**receipt, 'input_fingerprint': cache['input_fingerprint']}, prepared_path=Path(cache['path']),
        echo_progress=True, label=args.ordering)
    _atomic_json(args.output / f'{args.ordering}_audited.json', {**totals, 'days': len(daily)})


if __name__ == '__main__':
    main()
