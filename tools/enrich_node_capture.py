"""Compatibility entrypoint for joining node captures with transaction data."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cryptonome.sources.esplora import (  # noqa: E402
    DEFAULT_BASE_URL,
    EsploraClient,
    FetchError,
    NotFoundError,
    _normalise_transaction,
)
from cryptonome.sources.node_capture import (  # noqa: E402
    build_parser,
    collect_node_capture,
    main,
)


if __name__ == "__main__":
    raise SystemExit(main())
