PY ?= python3
export PYTHONPATH := src

.PHONY: install demo test dashboard vendor-d3 clean preflight
install:
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -r requirements-optional.txt || true

demo:                 ## generate synthetic data, analyse, evaluate, write reports to ./out
	$(PY) -m cryptonome demo --out out

test:
	$(PY) -m unittest discover -s tests -t . -v

dashboard:            ## launch the dashboard with fetched real blockchain data
	$(PY) -m cryptonome dashboard --tx out_real/btc_blocks.json

vendor-d3:            ## run once while online; D3 is then used by the graph view (works offline afterwards)
	curl -L -o src/cryptonome/dashboard/static/vendor/d3.min.js https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js

clean:
	rm -rf out build *.egg-info .pytest_cache

preflight:            ## run on the presentation laptop before the demo
	$(PY) tools/preflight.py
