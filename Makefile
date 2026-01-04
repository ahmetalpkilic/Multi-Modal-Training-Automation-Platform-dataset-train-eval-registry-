.PHONY: install lint test

install:
	python -m pip install -e .
	python -m pip install -U ruff pytest

lint:
	ruff format .
	ruff check .

test:
	pytest
