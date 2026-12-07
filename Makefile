DATA ?= data/AI_sample_CAD
OUT ?= out

.PHONY: install lint test demo calibrate benchmark

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests
	mypy src

test:
	pytest -q --cov --cov-report=term-missing

demo:
	cadcheck run --case $(DATA) --out $(OUT)
	cadcheck run --case $(DATA)/TestCase2 --out $(OUT)

calibrate:
	cadcheck calibrate --case $(DATA) --case $(DATA)/TestCase2 --out configs/calibration.json

benchmark:
	cadcheck benchmark --case $(DATA) --case $(DATA)/TestCase2 --out runs/benchmark
