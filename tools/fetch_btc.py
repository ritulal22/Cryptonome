"""Compatibility entrypoint for the packaged Esplora transaction collector."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cryptonome.sources.esplora import (  # noqa: E402
    DEFAULT_BASE_URL,
    PAGE_SIZE,
    USER_AGENT,
    EsploraClient,
    FetchError,
    NotFoundError,
    _add_common_options,
    _normalise_transaction,
    _transaction_addresses,
    build_parser,
    crawl_address,
    fetch_blocks,
    main,
    write_transactions,
)


if __name__ == "__main__":
    raise SystemExit(main())
