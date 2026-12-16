"""Read-only Brev GPU catalog. Importing this module requires no Brev installation."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path


class BrevError(ValueError):
    """Safe diagnostic for a catalog user."""


@dataclass(frozen=True)
class Offer:
    type: str
    provider: str
    cloud: str | None
    gpu_name: str
    gpu_count: int
    vram_per_gpu_gb: int
    total_vram_gb: int
    ram_gb: Decimal | None
    arch: str | None
    capability: Decimal | None
    stoppable: bool | None
    disk_min_gb: int | None
    disk_max_gb: int | None
    target_disk_gb: int | None
    disk_price_per_gb_mo: Decimal | None
    price_per_hour: Decimal


def _number(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
        raise ValueError
    number = Decimal(value)
    if not number.is_finite() or number < 0 or number > 10**15:
        raise ValueError
    if int(number.as_tuple().exponent) < -30:
        raise ValueError
    return number


def _offer(row: dict) -> Offer:
    def text(key: str) -> str:
        value = row[key]
        if not isinstance(value, str) or not value.strip() or not value.isprintable():
            raise ValueError
        return value

    def size(key: str) -> int:
        value = _number(row[key])
        if not value or value != int(value):
            raise ValueError
        return int(value)

    def optional_size(key: str) -> int | None:
        return size(key) if row.get(key) is not None else None

    count, per_gpu, total = (
        size("gpu_count"),
        size("vram_per_gpu_gb"),
        size("total_vram_gb"),
    )
    # LaunchPad reports two zero bounds for unreported disk capacity.
    if all(
        row.get(k) is not None and _number(row[k]) == 0
        for k in ("disk_min_gb", "disk_max_gb")
    ):
        minimum = maximum = None
    else:
        minimum, maximum = optional_size("disk_min_gb"), optional_size("disk_max_gb")
    target = optional_size("target_disk_gb")
    bounds = [v for v in (minimum, target, maximum) if v is not None]
    price = _number(row["price_per_hour"])
    if count * per_gpu != total or bounds != sorted(bounds) or not price:
        raise ValueError
    stoppable = row.get("stoppable")
    if stoppable is not None and not isinstance(stoppable, bool):
        raise ValueError
    disk_rate = row.get("disk_price_per_gb_mo")
    capability = row.get("capability")
    return Offer(
        type=text("type"),
        provider=text("provider"),
        cloud=text("cloud") if row.get("cloud") is not None else None,
        gpu_name=text("gpu_name"),
        gpu_count=count,
        vram_per_gpu_gb=per_gpu,
        total_vram_gb=total,
        ram_gb=_number(row["ram_gb"]) if row.get("ram_gb") is not None else None,
        arch=text("arch") if row.get("arch") is not None else None,
        capability=(_number(capability) or None) if capability is not None else None,
        stoppable=stoppable,
        disk_min_gb=minimum,
        disk_max_gb=maximum,
        target_disk_gb=target,
        disk_price_per_gb_mo=_number(disk_rate) if disk_rate is not None else None,
        price_per_hour=price,
    )


def parse_catalog(payload: str) -> tuple[Offer, ...]:
    def unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError
        return fields

    try:
        rows = json.loads(
            payload,
            parse_float=Decimal,
            parse_constant=_number,
            object_pairs_hook=unique_fields,
        )
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError
        return tuple(_offer(row) for row in rows)
    except (ValueError, KeyError, TypeError, InvalidOperation, RecursionError):
        raise BrevError("Invalid GPU catalog") from None


def _search_gpu() -> str:
    import subprocess

    from kleinpanic.preflight import preflight_subprocess_command

    argv = ["brev", "search", "gpu", "--json"]
    preflight_subprocess_command(argv, boundary_id="BND-023")
    try:
        return subprocess.run(
            argv,
            shell=False,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError, UnicodeError):
        raise BrevError(
            "Brev GPU search failed; check CLI installation and access"
        ) from None


@dataclass(frozen=True)
class BrevClient:
    runner: Callable[[], str] = _search_gpu

    def search_gpu(self) -> tuple[Offer, ...]:
        return parse_catalog(self.runner())


BUDGET = Decimal("10")
MONTH_HOURS = Decimal("730")


@dataclass(frozen=True)
class Request:
    hours: Decimal
    reserve_usd: Decimal
    min_vram_gb: int = 96
    min_ram_gb: int = 128
    min_disk_gb: int = 600
    min_per_gpu_gb: int | None = None
    sharded: bool = False
    total_budget_only: bool = False

    def __post_init__(self) -> None:
        if not _number(self.hours) or not 0 < _number(self.reserve_usd) < BUDGET:
            raise ValueError
        sizes = [self.min_vram_gb, self.min_ram_gb, self.min_disk_gb]
        if self.min_per_gpu_gb is not None:
            sizes.append(self.min_per_gpu_gb)
        if any(type(n) is not int or not _number(n) for n in sizes):
            raise ValueError


@dataclass(frozen=True)
class Projection:
    offer: Offer
    disk_gb: int
    rate: Decimal
    total: Decimal | None
    status: str
    reasons: tuple[str, ...]


def project(offer: Offer, request: Request) -> Projection:
    rejected: list[str] = []
    unknown: list[str] = []
    floor = request.min_per_gpu_gb or 0
    if not request.sharded:
        floor = max(floor, request.min_vram_gb)
        if offer.gpu_count != 1:
            rejected.append("requires one GPU")
    elif offer.total_vram_gb < request.min_vram_gb:
        rejected.append("insufficient aggregate VRAM")
    if offer.vram_per_gpu_gb < floor:
        rejected.append("insufficient per-device VRAM")
    if offer.ram_gb is None:
        unknown.append("RAM unknown")
    elif offer.ram_gb < request.min_ram_gb:
        rejected.append("insufficient RAM")

    disk = max(request.min_disk_gb, offer.disk_min_gb or 0)
    if offer.disk_max_gb is not None and disk > offer.disk_max_gb:
        rejected.append("disk too small")
    if offer.disk_min_gb is None or offer.disk_max_gb is None:
        unknown.append("disk range unknown")
    if not offer.disk_price_per_gb_mo:
        unknown.append("disk billing unknown")

    # Keep comparisons in 730-hour units to avoid rounding repeating divisions.
    # Inputs have <=16 integral and <=30 fractional digits; allow three factors.
    with localcontext(prec=150):
        monthly = offer.price_per_hour * MONTH_HOURS
        known = bool(offer.disk_price_per_gb_mo and offer.disk_min_gb is not None)
        if known and offer.disk_price_per_gb_mo is not None:
            monthly += disk * offer.disk_price_per_gb_mo
        scaled = monthly * request.hours + request.reserve_usd * MONTH_HOURS
        if not request.total_budget_only and monthly >= MONTH_HOURS:
            rejected.append("rate >= $1/h")
        if scaled > BUDGET * MONTH_HOURS:
            rejected.append("over budget")
        status = "REJECTED" if rejected else "UNCERTAIN" if unknown else "ESTIMATE"
        return Projection(
            offer,
            disk,
            monthly / MONTH_HOURS,
            scaled / MONTH_HOURS if known else None,
            status,
            tuple(rejected + unknown),
        )


def _report(offers: tuple[Offer, ...], request: Request) -> None:
    groups = ("ESTIMATE", "UNCERTAIN", "REJECTED")
    rows = sorted(
        (project(o, request) for o in offers),
        key=lambda p: (groups.index(p.status), p.rate, p.offer.provider, p.offer.type),
    )
    mode = "sharded (hypothetical only)" if request.sharded else "single-device"
    print(
        f"Dry run: {mode}; {request.hours} h including bring-up and work; "
        f"egress/teardown reserve ${request.reserve_usd} once."
    )
    target = "" if request.total_budget_only else "<$1/h and "
    print(
        "Assume separately billed disk: GB × monthly $/GB / 730 h. "
        f"Target {target}<=$10 including reserve. Not a live balance or guaranteed bill."
    )
    for p in rows:
        o = p.offer
        if p.total is None:
            minimum = p.rate * request.hours + request.reserve_usd
            cost = (
                f"compute-only lower bound ${p.rate:.6f}/h minimum=${minimum:.2f} "
                "including reserve; total=unknown remaining=unknown"
            )
        else:
            cost = f"${p.rate:.6f}/h total=${p.total:.2f} remaining=${BUDGET - p.total:.2f}"
        print(
            f"{p.status} {o.provider}/{o.type} {o.gpu_name}: "
            f"{o.gpu_count} x {o.vram_per_gpu_gb} GB ({o.total_vram_gb} GB total), "
            f"RAM {o.ram_gb or '?'} GB, requested disk {p.disk_gb} GB; "
            f"cloud={o.cloud or '?'} arch={o.arch or '?'} default disk={o.target_disk_gb or '?'} GB; {cost}; "
            f"{', '.join(p.reasons) or 'meets comparison thresholds'}"
        )
    if not rows or rows[0].status != "ESTIMATE":
        print(
            "No fit with verified inputs under these constraints."
            if rows
            else "No fit: empty catalog."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dry-run", action="store_true", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--catalog-json", type=Path)
    source.add_argument(
        "--search", action="store_true", help="Query the live Brev GPU catalog"
    )
    parser.add_argument("--hours", required=True, help="Bring-up plus work time")
    parser.add_argument(
        "--reserve-usd", required=True, help="Egress and teardown reserve"
    )
    parser.add_argument(
        "--sharded",
        action="store_true",
        help="Compare aggregate VRAM only hypothetically",
    )
    parser.add_argument(
        "--total-budget-only",
        action="store_true",
        help="Allow rates >= $1/h while enforcing the $10 total with reserve",
    )
    parser.add_argument("--min-vram-gb", type=int, default=96)
    parser.add_argument("--min-per-gpu-gb", type=int)
    parser.add_argument("--min-ram-gb", type=int, default=128)
    parser.add_argument("--min-disk-gb", type=int, default=600)
    args = parser.parse_args(argv)
    try:
        request = Request(
            Decimal(args.hours),
            Decimal(args.reserve_usd),
            args.min_vram_gb,
            args.min_ram_gb,
            args.min_disk_gb,
            args.min_per_gpu_gb,
            args.sharded,
            args.total_budget_only,
        )
    except (ValueError, InvalidOperation):
        parser.error(
            "Use positive finite hours, positive GB minima and a reserve strictly between $0 and $10"
        )
    try:
        offers = (
            BrevClient().search_gpu()
            if args.search
            else parse_catalog(args.catalog_json.read_text(encoding="utf-8"))
        )
    except BrevError as error:
        parser.error(str(error))
    except (OSError, UnicodeError):
        parser.error("Unable to read catalog file")
    _report(offers, request)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
