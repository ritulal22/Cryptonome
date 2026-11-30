import importlib, os, sys, tempfile, unittest
from pathlib import Path
from unittest import mock

from . import common
from cryptonome import cli


class CliTests(unittest.TestCase):
    def test_generate_analyze_trace(self):
        tmp = Path(tempfile.mkdtemp())
        self.assertEqual(cli.main(["generate", "--out", str(tmp / "d"), "--no-extra", "--wallets", "120", "--days", "20"]), 0)
        out = tmp / "out"
        rc = cli.main(["analyze", "--tx", str(tmp / "d/transactions.csv"), "--net", str(tmp / "d/network.csv"), "--out", str(out),
                       "--save-model", str(tmp / "m.joblib"), "--no-timeline"])
        self.assertEqual(rc, 0)
        for f in ("report.html", "report.json", "alerts.csv"):
            self.assertTrue((out / f).exists())
        self.assertEqual(cli.main(["analyze", "--tx", str(tmp / "d/transactions.csv"), "--net", str(tmp / "d/network.csv"),
                                   "--out", str(out), "--model", str(tmp / "m.joblib"), "--no-timeline"]), 0)
        self.assertEqual(cli.main(["evaluate", "--tx", str(tmp / "d/transactions.csv"), "--net", str(tmp / "d/network.csv"),
                                   "--truth", str(tmp / "d/ground_truth.csv")]), 0)

    def test_errors_return_code_2(self):
        self.assertEqual(cli.main(["analyze", "--tx", "/no/such/file.csv"]), 2)


class _Stop(Exception):
    pass


def _stub_streamlit():
    """Minimal fake `streamlit` that records nothing but lets app.py run top-to-bottom."""
    st = mock.MagicMock(name="streamlit")
    st.session_state = {}
    st.cache_resource = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))
    cols = lambda spec, *a, **k: [mock.MagicMock() for _ in range(spec if isinstance(spec, int) else len(spec))]
    st.columns.side_effect = cols; st.sidebar.columns.side_effect = cols
    st.tabs.side_effect = lambda labels: [mock.MagicMock() for _ in labels]
    st.sidebar.radio.side_effect = lambda label, options, **k: "Local paths"
    st.sidebar.text_input.side_effect = lambda label, value="", **k: st.session_state.get(k.get("key"), value)
    st.sidebar.button.return_value = False
    st.multiselect.side_effect = lambda label, options, default=None, **k: default or []
    st.selectbox.side_effect = lambda label, options, **k: options[0]
    st.text_input.return_value = ""
    st.stop.side_effect = _Stop
    return st


class DashboardSmoke(unittest.TestCase):
    """Runs dashboard/app.py top-to-bottom against a fake `streamlit`. This catches NameErrors, wrong
    keys and logic bugs in OUR code; it cannot validate real Streamlit API usage."""

    def test_app_runs_with_stub(self):
        _, paths, res, _ = common.demo()
        st = _stub_streamlit()
        tx, net = (str(paths["transactions"]),), (str(paths["network"]),)
        st.session_state.update(res=res, key=("Local paths", tx, net, None))
        with tempfile.TemporaryDirectory() as data_dir:
            env = {
                "CRYPTONOME_TX": os.pathsep.join(tx),
                "CRYPTONOME_NET": os.pathsep.join(net),
                "CRYPTONOME_DATA_DIR": data_dir,
            }
            with mock.patch.dict(os.environ, env), mock.patch.dict(sys.modules, {"streamlit": st}):
                sys.modules.pop("cryptonome.dashboard.app", None)
                app = importlib.import_module("cryptonome.dashboard.app")  # executes main()
                self.assertIn("res", st.session_state)
                self.assertEqual(st.sidebar.radio.call_args[0][1], ["Local paths", "Upload files", "Synthetic demo"])
                self.assertEqual(st.tabs.call_args[0][0], [
                    "Overview", "Wallet Intelligence", "Behavioral Drift", "Graph Analysis",
                    "Risk Analysis", "Network Intelligence", "Investigation Path", "Reports",
                ])
                self.assertEqual(set(st.session_state["report_package"]), {"analysis_id", "html", "json", "csv"})
                self.assertIn(b"SELF-CONTAINED", st.session_state["report_package"]["html"])
                st.iframe.assert_called()
                self.assertIn("CryptonomeGraph.render", st.iframe.call_args[0][0])

                tx_file = mock.Mock(name="transactions.csv")
                tx_file.name = "transactions.csv"
                tx_file.getvalue.return_value = b"tx data"
                net_file = mock.Mock(name="network.csv")
                net_file.name = "network.csv"
                net_file.getvalue.return_value = b"net data"
                saved_tx = app._save_uploads([tx_file], "tx")
                saved_net = app._save_uploads([net_file], "net")
                self.assertEqual(Path(saved_tx[0]).read_bytes(), b"tx data")
                self.assertEqual(Path(saved_net[0]).read_bytes(), b"net data")

                app._save_dashboard_state({
                    "source": "Upload files",
                    "upload_tx": saved_tx,
                    "upload_net": saved_net,
                })
                st.session_state.pop("dashboard_saved_state")
                st.sidebar.radio.side_effect = lambda label, options, **kwargs: "Upload files"
                st.sidebar.file_uploader.return_value = []
                restored_tx, restored_net, _, _, _ = app.sidebar()
                self.assertEqual(restored_tx, saved_tx)
                self.assertEqual(restored_net, saved_net)

                app._save_dashboard_state({"source": "Local paths"})
                st.session_state.pop("dashboard_saved_state")
                st.session_state.pop("_dashboard_path_widgets_initialized", None)
                st.session_state.pop("dashboard_local_tx", None)
                st.session_state.pop("dashboard_local_net", None)
                st.sidebar.radio.side_effect = lambda label, options, **kwargs: "Local paths"
                with mock.patch.dict(os.environ, {"CRYPTONOME_TX": "", "CRYPTONOME_NET": ""}):
                    sample_tx, sample_net, _, _, _ = app.sidebar()
                self.assertEqual((sample_tx, sample_net), tuple((p,) for p in app._bundled_sample_paths()))
                self.assertTrue(st.session_state["dashboard_saved_state"]["bundled_sample"])

                app._save_dashboard_state({
                    "source": "Local paths",
                    "local_tx": "restored-transactions.csv",
                    "local_net": "restored-network.csv",
                })
                st.session_state.pop("dashboard_saved_state")
                st.session_state.pop("_dashboard_path_widgets_initialized", None)
                st.session_state.pop("dashboard_local_tx", None)
                st.session_state.pop("dashboard_local_net", None)
                with mock.patch.dict(os.environ, {"CRYPTONOME_TX": "", "CRYPTONOME_NET": ""}):
                    restored_tx, restored_net, _, _, _ = app.sidebar()
                self.assertEqual(restored_tx, ("restored-transactions.csv",))
                self.assertEqual(restored_net, ("restored-network.csv",))
        sys.modules.pop("cryptonome.dashboard.app", None)


if __name__ == "__main__":
    unittest.main()
