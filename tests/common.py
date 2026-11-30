import tempfile
from functools import lru_cache
from pathlib import Path

import pandas as pd

from cryptonome.config import Config
from cryptonome.enrich import GeoIPResolver
from cryptonome.pipeline import analyze_files
from cryptonome.synth import generate, write_dataset


@lru_cache(maxsize=1)
def demo():
    d = Path(tempfile.mkdtemp(prefix="cn_test_"))
    paths = write_dataset(generate(), d)
    resolver = GeoIPResolver(paths["geoip"], synthetic=True)
    res = analyze_files([paths["transactions"]], [paths["network"]], Config(), resolver=resolver)
    return d, paths, res, pd.read_csv(paths["truth"])
