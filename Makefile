.PHONY: install lint format typecheck test check demo demo-offline docker-build docker-demo-offline clean

PYTHON ?= python
CONFIG ?= examples/configs/sentinel-change.yaml

install:
	$(PYTHON) -m pip install -e ".[dev]"

format:
	ruff format .

lint:
	ruff format --check .
	ruff check .

typecheck:
	mypy eoflow

test:
	pytest -m "not cdse"

check: lint typecheck test

## Run full end-to-end pipeline offline using deterministic synthetic fixtures (no CDSE credentials required)
demo-offline:
	eoflow validate $(CONFIG)
	eoflow run $(CONFIG) --offline

## Run full end-to-end pipeline against real Copernicus Data Space Ecosystem (CDSE) Sentinel-2 L2A scenes
## Requires CDSE_S3_ACCESS_KEY and CDSE_S3_SECRET_KEY in environment or .env
demo:
	eoflow validate $(CONFIG)
	eoflow discover $(CONFIG) --show-assets
	eoflow run $(CONFIG)

docker-build:
	docker build -t eoflow:local .

docker-demo-offline: docker-build
	docker run --rm -v "$(CURDIR)/output:/app/output" eoflow:local run $(CONFIG) --offline

clean:
	rm -rf output .pytest_cache .mypy_cache .ruff_cache