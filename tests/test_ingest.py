import json, tempfile, unittest
from pathlib import Path

import numpy as np

from . import common  # noqa: F401  (sets sys.path)
from cryptonome import ingest


def write(tmp, name, text):
    p = Path(tmp) / name
    p.write_text(text)
    return p


class IngestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_csv_aliases_and_timestamps(self):
        p = write(self.tmp, "t.csv",
                  "tx_hash,time,from,to,value_sat\n"
                  "aa,2026-03-01T10:00:00Z,A1,B1,150000000\n"
                  "bb,1772359200,A1,C1,50000000\n"
                  "cc,1772359200000,B1,C1,10000000\n")
        df, rep = ingest.load_transactions(p)
        self.assertEqual(len(df), 3)
        self.assertAlmostEqual(df.loc[df.txid == "aa", "amount_btc"].iloc[0], 1.5)
        self.assertTrue(df["ts"].between(1.7e9, 1.8e9).all())
        self.assertEqual(rep.dropped, {})

    def test_bad_rows_are_dropped_and_reported(self):
        p = write(self.tmp, "t.csv",
                  "txid,timestamp,src,dst,amount\n"
                  "a,2026-03-01,A,B,1\n"
                  ",2026-03-01,A,B,1\n"            # no txid
                  "c,not-a-date,A,B,1\n"           # bad time
                  "d,2026-03-01,A,B,-5\n"          # bad amount
                  "e,2026-03-01,A,A,1\n"           # self transfer
                  "a,2026-03-01,A,B,1\n")          # duplicate
        df, rep = ingest.load_transactions(p)
        self.assertEqual(len(df), 1)
        self.assertEqual(sum(rep.dropped.values()), 5)

    def test_json_record_columns_detected_at_and_duplicate_txids(self):
        p = write(self.tmp, "enriched.csv",
                  'txid,detected_at,input_records,output_records\n'
                  '"ABC",2026-03-01T10:00:00Z,"[{""address"":""A""}]","[{""address"":""B"",""value"":0.4}]"\n'
                  '"ABC",2026-03-01T10:00:00Z,"[{""address"":""A""}]","[{""address"":""B"",""value"":0.4}]"\n')
        df, rep = ingest.load_transactions(p)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["txid"], "abc")
        self.assertEqual((df.iloc[0]["src"], df.iloc[0]["dst"]), ("A", "B"))
        self.assertAlmostEqual(df.iloc[0]["amount_btc"], 0.4)
        self.assertEqual(rep.dropped["duplicate row"], 1)
        self.assertTrue(any("not 64-character hexadecimal" in warning for warning in rep.warnings))

    def test_nested_json_proportional_allocation(self):
        tx = {"transactions": [{"txid": "t1", "time": "2026-03-01T00:00:00Z",
              "vin": [{"address": "I1", "value": 3.0}, {"address": "I2", "value": 1.0}],
              "vout": [{"address": "O1", "value": 2.0}, {"address": "I1", "value": 1.9}]}]}
        p = write(self.tmp, "t.json", json.dumps(tx))
        df, _ = ingest.load_transactions(p)
        # O1 receives 2.0 split 75/25 between inputs; change back to I1 from I1 is dropped, I2->I1 kept
        o1 = df[df.dst == "O1"].set_index("src")["amount_btc"]
        self.assertAlmostEqual(o1["I1"], 1.5); self.assertAlmostEqual(o1["I2"], 0.5)
        self.assertNotIn(("I1", "I1"), set(zip(df.src, df.dst)))

    def test_xml_nested_and_flat(self):
        nested = ('<txs><tx txid="x1" time="2026-03-01T00:00:00Z"><inputs><input address="A" value="1.0"/></inputs>'
                  '<outputs><output address="B" value="0.6"/><output address="C" value="0.4"/></outputs></tx>'
                  '<tx txid="x2" time="2026-03-02T00:00:00Z"><inputs><input address="B" value="0.6"/></inputs>'
                  '<outputs><output address="D" value="0.6"/></outputs></tx></txs>')
        df, _ = ingest.load_transactions(write(self.tmp, "n.xml", nested))
        self.assertEqual(len(df), 3); self.assertAlmostEqual(df.amount_btc.sum(), 1.6)
        flat = ("<records><record><txid>y1</txid><timestamp>2026-03-01T00:00:00Z</timestamp>"
                "<src_ip>10.0.0.1</src_ip><dst_ip>8.8.8.8</dst_ip><dst_port>8333</dst_port></record></records>")
        net, _ = ingest.load_network(write(self.tmp, "f.xml", flat))
        self.assertEqual(net.iloc[0]["src_ip"], "10.0.0.1"); self.assertEqual(net.iloc[0]["dst_port"], 8333)

    def test_xml_external_entities_not_resolved(self):
        secret = write(self.tmp, "secret.txt", "TOPSECRET")
        xml = (f'<?xml version="1.0"?><!DOCTYPE r [<!ENTITY x SYSTEM "{secret.as_uri()}">]>'
               '<records><record><txid>&x;</txid><timestamp>2026-03-01</timestamp><src>A</src><dst>B</dst><amount>1</amount></record>'
               '<record><txid>z</txid><timestamp>2026-03-01</timestamp><src>A</src><dst>B</dst><amount>1</amount></record></records>')
        df, _ = ingest.load_transactions(write(self.tmp, "x.xml", xml))
        self.assertFalse(df["txid"].astype(str).str.contains("TOPSECRET").any())

    def test_network_validation(self):
        p = write(self.tmp, "n.csv", "txid,timestamp,src_ip,dst_ip,src_port,dst_port\n"
                  "a,2026-03-01T00:00:00Z,1.2.3.4,5.6.7.8,40000,8333\n"
                  "b,2026-03-01T00:00:00Z,999.1.1.1,5.6.7.8,1,2\n"
                  "c,2026-03-01T00:00:00Z,2001:db8::1,5.6.7.8,70000,8333\n")
        df, rep = ingest.load_network(p)
        self.assertEqual(len(df), 2); self.assertTrue(np.isnan(df.iloc[1]["src_port"]))

    def test_unsupported_and_missing(self):
        with self.assertRaises(ValueError):
            ingest.read_records(write(self.tmp, "x.pdf", "x"))
        with self.assertRaises(FileNotFoundError):
            ingest.read_records(Path(self.tmp) / "nope.csv")

    def test_multi_format_equivalence(self):
        d, paths, _, _ = common.demo()
        a, _ = ingest.load_transactions(paths["transactions"])
        b, _ = ingest.load_transactions(paths["transactions_json"])
        key = lambda df: sorted(zip(df.txid, df.src, df.dst, df.amount_btc.round(6)))
        self.assertEqual(key(a), key(b))
        n1, _ = ingest.load_network(paths["network"]); n2, _ = ingest.load_network(paths["network_xml"])
        self.assertEqual(len(n1), len(n2))
        self.assertEqual(set(n1.src_ip), set(n2.src_ip))


if __name__ == "__main__":
    unittest.main()
