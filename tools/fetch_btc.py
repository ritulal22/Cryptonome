"""Fetch confirmed Bitcoin transactions from an Esplora-compatible public API."""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import time
from pathlib import Path
from typing import Callable, Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen


DEFAULT_BASE_URL = "https://blockstream.info/api"
PAGE_SIZE = 25
USER_AGENT = "Cryptonome-Bitcoin-Data-Fetcher/1.0"


class FetchError(RuntimeError):
    """Raised when an Esplora request or response cannot be used."""


class NotFoundError(FetchError):
    """Raised when an Esplora resource does not exist."""


class EsploraClient:
    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        *,
        timeout: float = 20.0,
        retries: int = 3,
        interval: float = 0.4,
        opener: Callable = urlopen,
        sleeper: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        parsed = urlsplit(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("base URL must be an absolute HTTP or HTTPS URL")
        if timeout <= 0 or retries < 0 or interval < 0:
            raise ValueError("timeout must be positive; retries and interval cannot be negative")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.interval = interval
        self.opener = opener
        self.sleeper = sleeper
        self.clock = clock
        self._last_request: float | None = None

    def _wait_for_slot(self) -> None:
        now = self.clock()
        if self._last_request is not None:
            delay = self.interval - (now - self._last_request)
            if delay > 0:
                self.sleeper(delay)
        self._last_request = self.clock()

    @staticmethod
    def _retry_after(error: HTTPError) -> float | None:
        value = error.headers.get("Retry-After") if error.headers else None
        if not value:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                retry_time = parsedate_to_datetime(value)
                if retry_time.tzinfo is None:
                    retry_time = retry_time.replace(tzinfo=timezone.utc)
                return max(0.0, (retry_time - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                return None

    def _get(self, path: str) -> bytes:
        url = f"{self.base_url}/{path.lstrip('/')}"
        request = Request(url, headers={"Accept": "application/json", "User-Agent": USER_AGENT})
        for attempt in range(self.retries + 1):
            self._wait_for_slot()
            try:
                with self.opener(request, timeout=self.timeout) as response:
                    return response.read()
            except HTTPError as exc:
                if exc.code == 404:
                    raise NotFoundError(f"Esplora returned HTTP 404 for {path}") from exc
                retryable = exc.code == 429 or 500 <= exc.code < 600
                if not retryable or attempt == self.retries:
                    raise FetchError(f"Esplora returned HTTP {exc.code} for {path}") from exc
                delay = self._retry_after(exc)
                self.sleeper(delay if delay is not None else min(0.5 * (2 ** attempt), 30.0))
            except (URLError, TimeoutError, OSError) as exc:
                if attempt == self.retries:
                    raise FetchError(f"Esplora request failed for {path}: {exc}") from exc
                self.sleeper(min(0.5 * (2 ** attempt), 30.0))
        raise FetchError(f"Esplora request failed for {path}")

    def get_json(self, path: str):
        try:
            return json.loads(self._get(path).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FetchError(f"Esplora returned invalid JSON for {path}") from exc

    def get_text(self, path: str) -> str:
        try:
            return self._get(path).decode("utf-8").strip()
        except UnicodeDecodeError as exc:
            raise FetchError(f"Esplora returned invalid text for {path}") from exc

    def address_transactions(self, address: str, limit: int) -> Iterator[dict]:
        """Yield confirmed transaction pages for an address, following Esplora cursors."""
        cursor = None
        remaining = limit
        while remaining > 0:
            encoded_address = quote(address, safe="")
            path = f"/address/{encoded_address}/txs"
            if cursor:
                path += f"/chain/{quote(cursor, safe='')}"
            batch = self.get_json(path)
            if not isinstance(batch, list):
                raise FetchError(f"Esplora returned a non-list transaction page for {path}")
            if not batch:
                break
            page = batch[:remaining]
            for tx in page:
                if isinstance(tx, dict):
                    yield tx
            remaining -= len(page)
            if len(page) < PAGE_SIZE or len(page) < len(batch):
                break
            next_cursor = batch[-1].get("txid") if isinstance(batch[-1], dict) else None
            if not next_cursor or next_cursor == cursor:
                break
            cursor = str(next_cursor)

    def block_transactions(self, block_hash: str, limit: int) -> Iterator[dict]:
        """Yield transaction pages from a block, using Esplora's 25-item offsets."""
        start = 0
        remaining = limit
        while remaining > 0:
            path = f"/block/{quote(block_hash, safe='')}/txs/{start}"
            batch = self.get_json(path)
            if not isinstance(batch, list):
                raise FetchError(f"Esplora returned a non-list transaction page for {path}")
            if not batch:
                break
            page = batch[:remaining]
            for tx in page:
                if isinstance(tx, dict):
                    yield tx
            remaining -= len(page)
            if len(page) < PAGE_SIZE or len(page) < len(batch):
                break
            start += len(page)


def _transaction_addresses(tx: dict) -> set[str]:
    addresses = set()
    for vin in tx.get("vin", []):
        prevout = vin.get("prevout") or {}
        address = prevout.get("scriptpubkey_address")
        if address and not vin.get("is_coinbase"):
            addresses.add(str(address))
    for vout in tx.get("vout", []):
        address = vout.get("scriptpubkey_address")
        if address:
            addresses.add(str(address))
    return addresses


def _normalise_transaction(tx: dict) -> dict | None:
    txid = tx.get("txid")
    status = tx.get("status") or {}
    if status.get("confirmed") is False:
        return None
    timestamp = status.get("block_time") or tx.get("block_time") or tx.get("time")
    if not txid or timestamp is None:
        return None

    vin = []
    for item in tx.get("vin", []):
        if item.get("is_coinbase"):
            continue
        prevout = item.get("prevout") or {}
        address = prevout.get("scriptpubkey_address")
        value = prevout.get("value")
        if address and isinstance(value, (int, float)) and value > 0:
            vin.append({"address": str(address), "value_sat": int(value)})

    vout = []
    for item in tx.get("vout", []):
        address = item.get("scriptpubkey_address")
        value = item.get("value")
        if address and isinstance(value, (int, float)) and value > 0:
            vout.append({"address": str(address), "value_sat": int(value)})

    if not vin or not vout:
        return None
    return {"txid": str(txid), "time": int(timestamp), "vin": vin, "vout": vout}


def crawl_address(
    client: EsploraClient,
    seed: str,
    *,
    depth: int = 2,
    max_tx: int = 4000,
) -> list[dict]:
    if not seed.strip():
        raise ValueError("seed address cannot be empty")
    if depth < 0 or max_tx <= 0:
        raise ValueError("depth cannot be negative and max-tx must be positive")

    transactions: dict[str, dict] = {}
    queue = deque([(seed.strip(), 0)])
    queued = {seed.strip()}
    visited = set()
    while queue and len(transactions) < max_tx:
        address, current_depth = queue.popleft()
        if address in visited:
            continue
        visited.add(address)
        remaining = max_tx - len(transactions)
        for raw_tx in client.address_transactions(address, remaining):
            txid = raw_tx.get("txid")
            if not txid or str(txid) in transactions:
                continue
            tx = _normalise_transaction(raw_tx)
            if tx is None:
                continue
            transactions[tx["txid"]] = tx
            if current_depth < depth:
                for related in sorted(_transaction_addresses(raw_tx) - {address}):
                    if related not in visited and related not in queued:
                        queued.add(related)
                        queue.append((related, current_depth + 1))
            if len(transactions) >= max_tx:
                break
    return list(transactions.values())


def fetch_blocks(
    client: EsploraClient,
    *,
    blocks: int = 12,
    max_tx: int = 4000,
) -> list[dict]:
    if blocks <= 0 or max_tx <= 0:
        raise ValueError("blocks and max-tx must be positive")
    try:
        tip_height = int(client.get_text("/blocks/tip/height"))
    except ValueError as exc:
        raise FetchError("Esplora returned an invalid tip height") from exc

    transactions: dict[str, dict] = {}
    for height in range(tip_height, max(-1, tip_height - blocks), -1):
        if len(transactions) >= max_tx:
            break
        block_hash = client.get_text(f"/block-height/{height}")
        if not block_hash:
            raise FetchError(f"Esplora returned an empty block hash for height {height}")
        remaining = max_tx - len(transactions)
        for raw_tx in client.block_transactions(block_hash, remaining):
            txid = raw_tx.get("txid")
            if not txid or str(txid) in transactions:
                continue
            tx = _normalise_transaction(raw_tx)
            if tx is not None:
                transactions[tx["txid"]] = tx
            if len(transactions) >= max_tx:
                break
    return list(transactions.values())


def write_transactions(transactions: list[dict], output: str | Path) -> Path:
    if not transactions:
        raise FetchError("No usable confirmed transactions were fetched; no output was written")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"transactions": transactions}, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def _add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-tx", type=int, default=4000, help="maximum usable transactions to save")
    parser.add_argument("--out", required=True, help="output JSON path")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Esplora API base URL")
    parser.add_argument("--timeout", type=float, default=20.0, help="request timeout in seconds")
    parser.add_argument("--retries", type=int, default=3, help="retries for transient failures")
    parser.add_argument("--interval", type=float, default=0.4, help="minimum seconds between requests")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    address = subparsers.add_parser("address", help="crawl confirmed history from a Bitcoin address")
    address.add_argument("--seed", required=True, help="Bitcoin address to start from")
    address.add_argument("--depth", type=int, default=2, help="counterparty crawl depth")
    _add_common_options(address)
    blocks = subparsers.add_parser("blocks", help="fetch the latest confirmed blocks")
    blocks.add_argument("--blocks", type=int, default=12, help="number of latest blocks to inspect")
    _add_common_options(blocks)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        client = EsploraClient(
            args.base_url,
            timeout=args.timeout,
            retries=args.retries,
            interval=args.interval,
        )
        if args.command == "address":
            transactions = crawl_address(client, args.seed, depth=args.depth, max_tx=args.max_tx)
        else:
            transactions = fetch_blocks(client, blocks=args.blocks, max_tx=args.max_tx)
        output = write_transactions(transactions, args.out)
    except (FetchError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Saved {len(transactions):,} transactions to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
