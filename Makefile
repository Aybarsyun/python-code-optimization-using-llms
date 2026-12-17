.PHONY: setup check test selftest lint typecheck demo image wheel
PYTHON ?= python

setup:
	$(PYTHON) -m pip install -e '.[dev]'

# The deterministic check, shared by contributors and CI: no test here depends on measured speed.
check: lint typecheck test

test:
	$(PYTHON) -m compileall -q src tests examples tools
	$(PYTHON) -m pytest -m 'not timing and not docker' -n 4

# Timing-dependent tests (`timing` marker): serial, alone, on an idle host.
selftest:
	$(PYTHON) -m pytest -m timing -p no:xdist -v

lint:
	$(PYTHON) -m ruff check .

typecheck:
	$(PYTHON) -m mypy

demo:
	llmopt run examples/ordered_dedup/task.toml --config configs/demo.toml --backend local --allow-unsafe-local

image:
	docker build -t llmopt-runner:0.1.0 .

wheel:
	$(PYTHON) -m build
