"""Pin descriptive indexed route evidence without compiling a playable policy."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sqlite3

from .discovery_graph import _route_evidence
from .discovery_states import VERSION
from .storage import canonical


@dataclass(frozen=True)
class RouteReceipt:
    """Canonical evidence bytes, not a proof of delivery, success or approval."""

    data: bytes

    @property
    def digest(self):
        return sha256(self.data).hexdigest()


def make_route_receipt(root, sessions, start, goal, *, max_hops=6):
    """Rebuild an exact contextual route and pin all selected evidence rows."""
    result, sources = _route_evidence(root, sessions, start, goal, max_hops)
    return _receipt_from_route(result, sources, start, goal, max_hops)


def _receipt_from_route(result, sources, start, goal, max_hops):
    if result["status"] != "candidate":
        raise ValueError(f"No supported route to pin: {result['status']}")
    if len({s["evidence_sha256"] for s in sources}) != len(sources):
        raise ValueError("Duplicate route source evidence")
    # Pin all selected sources (even those not chosen as support for an edge):
    # conflicting outcomes in any of them can block the candidate.
    payload = dict(
        schema_version=1, format="discovery-route-receipt-v1",
        state_encoder=VERSION, discovery_scope_sha256=result["scope"],
        start=start, goal=goal, max_hops=max_hops,
        sources=sources, steps=result["steps"], authority="descriptive_only",
        verified_delivery=False, approved_for_play=False,
    )
    return RouteReceipt(canonical(payload).encode("utf-8"))


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--sessions", required=True, nargs="+")
    parser.add_argument("--start", required=True)
    parser.add_argument("--goal", required=True)
    parser.add_argument("--max-hops", type=int, default=6)
    args = parser.parse_args(argv)
    try:
        receipt = make_route_receipt(args.profile, args.sessions, args.start, args.goal,
                                     max_hops=args.max_hops)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))
    # Canonical payload on stdout; use its SHA-256 to pin these exact bytes,
    # including no trailing newline, just like local strategy bundle data.
    print(receipt.data.decode("utf-8"), end="")


if __name__ == "__main__":
    main()
