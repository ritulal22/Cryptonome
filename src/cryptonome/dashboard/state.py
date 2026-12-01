"""Local dashboard settings and uploaded-file persistence."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import streamlit as st

ALLOWED = {".csv", ".json", ".jsonl", ".xml", ".tsv"}


def _storage_dir() -> Path:
    configured = os.environ.get("CRYPTONOME_DATA_DIR")
    if configured:
        root = Path(configured).expanduser()
    elif os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        root /= Path("Cryptonome") / "dashboard"
    else:
        root = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
        root /= Path("cryptonome") / "dashboard"
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp.write(content)
            temp_path = Path(temp.name)
        os.replace(temp_path, path)
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()


def _load_dashboard_state() -> dict:
    if "dashboard_saved_state" in st.session_state:
        return st.session_state["dashboard_saved_state"]
    try:
        path = _storage_dir() / "dashboard_state.json"
        state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if not isinstance(state, dict):
            raise ValueError("saved dashboard state must be a JSON object")
    except (OSError, ValueError) as exc:
        st.sidebar.warning(f"Could not restore saved dashboard settings: {exc}")
        state = {}
    st.session_state["dashboard_saved_state"] = state
    return state


def _save_dashboard_state(state: dict) -> None:
    content = json.dumps(state, indent=2).encode("utf-8")
    _atomic_write(_storage_dir() / "dashboard_state.json", content)
    st.session_state["dashboard_saved_state"] = state


def _synthetic_demo_inputs() -> tuple[tuple[str, ...], tuple[str, ...], str]:
    cached = st.session_state.get("synthetic_demo_inputs")
    if cached:
        return cached
    from cryptonome.synth import generate, write_dataset

    directory = _storage_dir() / "synthetic-demo"
    directory.mkdir(parents=True, exist_ok=True)
    paths = write_dataset(generate(seed=7, n_wallets=120, days=14), directory, extra_formats=False)
    cached = ((str(paths["transactions"]),), (str(paths["network"]),), str(paths["geoip"]))
    st.session_state["synthetic_demo_inputs"] = cached
    return cached


def _bundled_sample_paths() -> tuple[str, str] | None:
    data_dir = Path(__file__).resolve().parents[3] / "data"
    tx_path = data_dir / "transactions.csv"
    net_path = data_dir / "network.csv"
    if tx_path.is_file() and net_path.is_file():
        return str(tx_path), str(net_path)
    return None


def _save_uploads(files, tag: str) -> tuple:
    out = []
    directory = _storage_dir() / "uploads"
    for uploaded in files or []:
        ext = Path(uploaded.name).suffix.lower()
        if ext not in ALLOWED:
            st.warning(f"Skipped {uploaded.name}: unsupported type {ext}")
            continue
        content = uploaded.getvalue()
        digest = hashlib.sha256(content).hexdigest()
        path = directory / f"{tag}_{digest}{ext}"
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            _atomic_write(path, content)
        out.append(str(path))
    return tuple(out)


def _restored_uploads(saved: dict, key: str) -> tuple:
    paths = saved.get(key, ())
    if not isinstance(paths, (list, tuple)):
        st.sidebar.warning(f"Saved upload list '{key}' is invalid and was ignored.")
        return ()
    restored = tuple(path for path in paths if isinstance(path, str) and Path(path).is_file())
    if len(restored) != len(paths):
        st.sidebar.warning("Some saved uploads could not be found; upload those files again.")
    return restored
