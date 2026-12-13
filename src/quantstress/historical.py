"""Verify and align a complete panel of daily UTC historical observations."""

import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
from typing import Iterator
from urllib.parse import urlparse

import numpy as np
from numpy.typing import NDArray


DAY = timedelta(days=1)
CSV_FIELDS = ["timestamp_utc", "asset", "currency", "interval", "value_kind", "value"]
REQUIRED_METADATA = {
    "schema_version", "data_kind", "input_format", "assets", "currency", "interval",
    "value_kind", "first_observation_utc", "last_observation_utc", "provider", "source_url",
    "retrieved_at_utc", "permitted_use", "license_url", "raw_sha256", "source_transformations",
}


@dataclass(frozen=True)
class HistoricalReturns:
    assets: tuple[str, ...]
    realized_at: tuple[datetime, ...]
    returns: NDArray[np.float64]
    provenance: dict

    def losses_usd(self, exposures: dict[str, float]) -> NDArray[np.float64]:
        if set(exposures) != set(self.assets) or not all(math.isfinite(value) for value in exposures.values()):
            raise ValueError("specify one finite signed USD exposure per manifest asset")
        with np.errstate(over="ignore", invalid="ignore"):
            return -(self.returns @ np.asarray([exposures[asset] for asset in self.assets]))


def utc_text(timestamp: datetime) -> str:
    return timestamp.isoformat(timespec="seconds").replace("+00:00", "Z")


def _utc(text: str) -> datetime:
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", text):
        raise ValueError(f"expected a UTC timestamp (YYYY-MM-DDTHH:MM:SSZ), got {text!r}")
    return datetime.fromisoformat(text)


def _manifest(path: str | Path) -> tuple[dict, datetime, datetime]:
    meta = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(meta, dict) or set(meta) != REQUIRED_METADATA:
        raise ValueError("manifest fields must match the historical v1 schema")
    for key in REQUIRED_METADATA - {"assets"}:
        if not isinstance(meta[key], str) or not meta[key].strip():
            raise ValueError(f"manifest {key} must be a nonempty string")
    if meta["schema_version"] != "1.0" or meta["data_kind"] != "observed":
        raise ValueError("expected an observed historical v1 manifest")
    if meta["currency"] != "USD" or meta["interval"] != "1d":
        raise ValueError("historical v1 requires USD and daily UTC observations (1d)")
    if meta["value_kind"] not in ("price", "simple_return"):
        raise ValueError("value_kind must be price or simple_return")
    assets = meta["assets"]
    if not isinstance(assets, list) or not assets or any(
        not isinstance(asset, str) or not re.fullmatch(r"[A-Z0-9][A-Z0-9._-]*", asset)
        for asset in assets
    ) or len(assets) != len(set(assets)):
        raise ValueError("assets must be a nonempty list of distinct uppercase identifiers")
    if meta["input_format"] == "coinmetrics_btc_daily":
        if assets != ["BTC"] or meta["value_kind"] != "price":
            raise ValueError("Coin Metrics BTC input requires the BTC USD price series")
    elif meta["input_format"] != "historical_csv":
        raise ValueError("unsupported historical input_format")
    for key in ("source_url", "license_url"):
        url = urlparse(meta[key])
        if url.scheme != "https" or not url.netloc:
            raise ValueError(f"manifest {key} must be an HTTPS URL")
    if not re.fullmatch(r"[0-9a-f]{64}", meta["raw_sha256"]):
        raise ValueError("raw_sha256 must be a lowercase SHA-256 hex digest")
    first, last = (_utc(meta[key]) for key in ("first_observation_utc", "last_observation_utc"))
    if first >= last or first != first.replace(hour=0, minute=0, second=0) or last != last.replace(hour=0, minute=0, second=0):
        raise ValueError("observation bounds must increase and fall on UTC midnight")
    if _utc(meta["retrieved_at_utc"]) < last:
        raise ValueError("retrieval time precedes the last completed observation")
    return meta, first, last


def _csv_rows(
    raw: bytes, meta: dict, first: datetime, last: datetime,
) -> Iterator[tuple[int, datetime, str, str]]:
    reader = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
    header = next(reader, [])
    is_coinmetrics = meta["input_format"] == "coinmetrics_btc_daily"
    if is_coinmetrics:
        if len(set(header)) != len(header) or not {"time", "PriceUSD"}.issubset(header):
            raise ValueError("Coin Metrics CSV requires unique time and PriceUSD columns")
        date_index, price_index = header.index("time"), header.index("PriceUSD")
    elif header != CSV_FIELDS:
        raise ValueError("expected CSV header " + ",".join(CSV_FIELDS))

    previous_close = None
    for row in reader:
        line = reader.line_num
        if len(row) != len(header):
            raise ValueError(f"CSV line {line}: expected {len(header)} fields")
        if is_coinmetrics:
            source_date = row[date_index]
            if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", source_date):
                raise ValueError(f"CSV line {line}: expected an ISO calendar date")
            day = date.fromisoformat(source_date)
            close = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) + DAY
            if previous_close is not None and close <= previous_close:
                raise ValueError(f"CSV line {line}: duplicate or unsorted source date")
            previous_close = close
            if first <= close <= last:
                yield line, close, "BTC", row[price_index]
        else:
            timestamp, asset, currency, interval, kind, value = row
            if (currency, interval, kind) != (meta["currency"], meta["interval"], meta["value_kind"]):
                raise ValueError(f"CSV line {line}: currency, interval or value kind differs from the manifest")
            yield line, _utc(timestamp), asset, value


def load_historical(source: str | Path, manifest: str | Path) -> HistoricalReturns:
    """Verify raw bytes and the complete timestamp/asset grid, then align returns."""
    meta, first, last = _manifest(manifest)
    raw = Path(source).read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["raw_sha256"]:
        raise ValueError("raw file SHA-256 does not match the manifest")

    assets = tuple(meta["assets"])
    days = (last - first).days + 1
    is_price = meta["value_kind"] == "price"
    timestamps, values = [], []
    try:
        for line, timestamp, asset, value in _csv_rows(raw, meta, first, last):
            day_index, asset_index = divmod(len(values), len(assets))
            if day_index >= days:
                raise ValueError(f"CSV line {line}: unexpected record after the declared coverage")
            expected_time = first + day_index * DAY
            expected_asset = assets[asset_index]
            if (timestamp, asset) != (expected_time, expected_asset):
                raise ValueError(
                    f"CSV line {line}: expected {utc_text(expected_time)} {expected_asset}, "
                    f"got {utc_text(timestamp)} {asset}; check gaps, duplicates, ordering and asset coverage"
                )
            try:
                number = float(value)
            except ValueError as exc:
                raise ValueError(f"CSV line {line}: missing or invalid numeric value") from exc
            if not math.isfinite(number) or (number <= 0 if is_price else number < -1):
                raise ValueError(f"CSV line {line}: invalid {meta['value_kind']} value {value!r}")
            if asset_index == 0:
                timestamps.append(timestamp)
            values.append(number)
    except csv.Error as exc:
        raise ValueError(f"malformed CSV: {exc}") from exc
    if len(values) != days * len(assets):
        day_index, asset_index = divmod(len(values), len(assets))
        raise ValueError(f"missing observation for {assets[asset_index]} at {utc_text(first + day_index * DAY)}")

    panel = np.asarray(values, dtype=float).reshape(days, len(assets))
    if is_price:
        with np.errstate(over="ignore"):
            panel = panel[1:] / panel[:-1] - 1
        timestamps = timestamps[1:]
        if not np.all(np.isfinite(panel)):
            raise ValueError("price ratio produced a nonfinite simple return")
    return HistoricalReturns(assets, tuple(timestamps), panel, meta)
