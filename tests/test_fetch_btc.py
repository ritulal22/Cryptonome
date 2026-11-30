import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.parse import urlsplit

from . import common  # noqa: F401
from cryptonome import ingest
from tools import fetch_btc


def esplora_tx(txid, src="seed", dst="peer1", *, coinbase=False, timestamp=1_700_000_000):
    vin = [{"is_coinbase": True}] if coinbase else [
        {"prevout": {"scriptpubkey_address": src, "value": 100_000_000}}
    ]
    return {
        "txid": txid,
        "vin": vin,
        "vout": [{"scriptpubkey_address": dst, "value": 90_000_000}],
        "status": {"confirmed": True, "block_time": timestamp},
    }


class MockEsploraHandler(BaseHTTPRequestHandler):
    routes = {}
    calls = []

    def do_GET(self):
        path = urlsplit(self.path).path
        type(self).calls.append(path)
        response = type(self).routes.get(path, (404, {"error": "not found"}))
        if isinstance(response, list):
            response = response.pop(0) if response and isinstance(response[0], tuple) else (200, response)
        status, body = response
        payload = body if isinstance(body, bytes) else (
            json.dumps(body).encode("utf-8") if isinstance(body, (dict, list, int)) else str(body).encode("utf-8")
        )
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_):
        pass


class FetchBtcTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), MockEsploraHandler)
        cls.server_thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.server_thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}/api"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.server_thread.join()

    def setUp(self):
        MockEsploraHandler.routes = {}
        MockEsploraHandler.calls = []
        self.client = fetch_btc.EsploraClient(self.base_url, interval=0, retries=0)

    def test_address_crawl_paginates_skips_coinbase_and_obeys_depth(self):
        first_page = [esplora_tx(f"tx{i:02d}") for i in range(24)]
        first_page.append(esplora_tx("coinbase", coinbase=True))
        MockEsploraHandler.routes = {
            "/api/address/seed/txs": first_page,
            "/api/address/seed/txs/chain/coinbase": [esplora_tx("tx24")],
            "/api/address/peer1/txs": [esplora_tx("counterparty-tx", src="peer1", dst="peer2")],
        }

        result = fetch_btc.crawl_address(self.client, "seed", depth=1, max_tx=40)

        self.assertEqual(len(result), 26)
        self.assertNotIn("coinbase", {tx["txid"] for tx in result})
        self.assertIn("/api/address/seed/txs/chain/coinbase", MockEsploraHandler.calls)
        self.assertIn("/api/address/peer1/txs", MockEsploraHandler.calls)
        self.assertNotIn("/api/address/peer2/txs", MockEsploraHandler.calls)

        output = Path(tempfile.mkdtemp()) / "crawl.json"
        fetch_btc.write_transactions(result, output)
        parsed, _ = ingest.load_transactions(output)
        self.assertEqual(len(parsed), 26)
        self.assertEqual(parsed.iloc[0]["amount_btc"], 0.9)

    def test_latest_blocks_fetches_tip_and_paginates(self):
        txs = [esplora_tx(f"block-tx{i:02d}") for i in range(25)]
        MockEsploraHandler.routes = {
            "/api/blocks/tip/height": (200, "100"),
            "/api/block-height/100": (200, "block-hash"),
            "/api/block/block-hash/txs/0": txs,
            "/api/block/block-hash/txs/25": [esplora_tx("block-tx25")],
        }

        result = fetch_btc.fetch_blocks(self.client, blocks=1, max_tx=30)

        self.assertEqual(len(result), 26)
        self.assertIn("/api/block/block-hash/txs/25", MockEsploraHandler.calls)

    def test_http_errors_are_reported_without_empty_success_output(self):
        MockEsploraHandler.routes = {"/api/blocks/tip/height": (503, {"error": "unavailable"})}

        with self.assertRaisesRegex(fetch_btc.FetchError, "HTTP 503"):
            fetch_btc.fetch_blocks(self.client, blocks=1, max_tx=10)
        with self.assertRaisesRegex(fetch_btc.FetchError, "No usable confirmed transactions"):
            fetch_btc.write_transactions([], Path(tempfile.mkdtemp()) / "empty.json")

    def test_http_429_retry_after_is_honoured(self):
        delays = []

        def opener(request, timeout):
            if len(delays) == 0:
                raise HTTPError(request.full_url, 429, "slow down", {"Retry-After": "0"}, None)
            return MockResponse(b"100")

        class FakeClock:
            now = 0

            def __call__(self):
                return self.now

        clock = FakeClock()

        def sleep(delay):
            delays.append(delay)
            clock.now += delay

        client = fetch_btc.EsploraClient(
            self.base_url, retries=1, interval=0, opener=opener, sleeper=sleep, clock=clock
        )
        self.assertEqual(client.get_text("/blocks/tip/height"), "100")
        self.assertEqual(delays, [0.0])


class MockResponse:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return self.body


if __name__ == "__main__":
    unittest.main()
