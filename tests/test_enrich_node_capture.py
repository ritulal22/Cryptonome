import csv
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from urllib.parse import urlsplit

from . import common  # noqa: F401
from cryptonome import ingest
from tools import enrich_node_capture
from tools.fetch_btc import EsploraClient, FetchError


class MockApiHandler(BaseHTTPRequestHandler):
    routes = {}
    calls = []

    def do_GET(self):
        path = urlsplit(self.path).path
        type(self).calls.append(path)
        status, body = type(self).routes.get(path, (404, {"error": "not found"}))
        payload = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_):
        pass


def api_tx(txid, confirmed, block_time=None):
    status = {"confirmed": confirmed}
    if block_time is not None:
        status["block_time"] = block_time
    return {
        "txid": txid,
        "status": status,
        "vin": [{"prevout": {"scriptpubkey_address": "wallet-in", "value": 100_000_000}}],
        "vout": [{"scriptpubkey_address": "wallet-out", "value": 90_000_000}],
    }


class EnrichNodeCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), MockApiHandler)
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}/api"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        MockApiHandler.routes = {}
        MockApiHandler.calls = []
        self.client = EsploraClient(self.base_url, interval=0, retries=0)
        self.tmp = Path(tempfile.mkdtemp())

    def write_capture(self, rows):
        path = self.tmp / "node_observations.csv"
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["txid", "timestamp", "src_ip", "dst_ip", "src_port", "dst_port"])
            writer.writerows(rows)
        return path

    def test_joins_owned_capture_and_uses_capture_time_for_unconfirmed_tx(self):
        capture = self.write_capture([
            ["confirmed-tx", "2026-03-01T10:00:00Z", "198.51.100.10", "127.0.0.1", 8333, 8333],
            ["unconfirmed-tx", "2026-03-01T10:02:00Z", "198.51.100.12", "127.0.0.1", 8333, 8333],
            ["unconfirmed-tx", "2026-03-01T10:01:00Z", "198.51.100.11", "127.0.0.1", 8333, 8333],
            ["not-indexed", "2026-03-01T10:03:00Z", "198.51.100.13", "127.0.0.1", 8333, 8333],
        ])
        MockApiHandler.routes = {
            "/api/tx/confirmed-tx": (200, api_tx("confirmed-tx", True, 1_700_000_000)),
            "/api/tx/unconfirmed-tx": (200, api_tx("unconfirmed-tx", False)),
            "/api/tx/not-indexed": (404, {"error": "not found"}),
        }

        out_dir = self.tmp / "joined"
        info = enrich_node_capture.collect_node_capture(
            capture, out_dir, client=self.client, max_tx=10
        )

        tx_data = json.loads((out_dir / "transactions.json").read_text(encoding="utf-8"))
        txs = {tx["txid"]: tx for tx in tx_data["transactions"]}
        self.assertEqual(set(txs), {"confirmed-tx", "unconfirmed-tx"})
        self.assertEqual(txs["confirmed-tx"]["time"], 1_700_000_000)
        self.assertTrue(txs["confirmed-tx"]["confirmed"])
        self.assertFalse(txs["unconfirmed-tx"]["confirmed"])
        self.assertEqual(txs["unconfirmed-tx"]["time_source"], "first_seen")
        self.assertEqual(
            txs["unconfirmed-tx"]["time"],
            int(ingest.parse_time(["2026-03-01T10:01:00Z"])[0]),
        )

        network, _ = ingest.load_network(out_dir / "network.csv")
        self.assertEqual(set(network.txid), set(txs))
        self.assertEqual(len(network), 3)
        self.assertEqual(info["transactions_not_found"], 1)
        self.assertIn("not evidence", info["peer_ip_caveat"])
        stored_info = json.loads((out_dir / "collection_info.json").read_text(encoding="utf-8"))
        self.assertEqual(stored_info["transactions_written"], 2)
        self.assertEqual(stored_info["network_observations_written"], 3)
        self.assertEqual(set(MockApiHandler.calls), {
            "/api/tx/confirmed-tx",
            "/api/tx/unconfirmed-tx",
            "/api/tx/not-indexed",
        })

    def test_api_failure_does_not_write_partial_outputs(self):
        capture = self.write_capture([
            ["failed-tx", "2026-03-01T10:00:00Z", "198.51.100.10", "127.0.0.1", 8333, 8333],
        ])
        MockApiHandler.routes = {"/api/tx/failed-tx": (503, {"error": "unavailable"})}
        out_dir = self.tmp / "partial"

        with self.assertRaisesRegex(FetchError, "HTTP 503"):
            enrich_node_capture.collect_node_capture(
                capture, out_dir, client=self.client, max_tx=10
            )
        self.assertFalse(out_dir.exists())


if __name__ == "__main__":
    unittest.main()
