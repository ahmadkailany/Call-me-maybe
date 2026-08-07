PYTHON ?= python3
SRC = src

all: run

install:
    $(PYTHON) -m pip install --upgrade pip
    $(PYTHON) -m pip install flake8 mypy pydantic numpy
    uv sync

run:
    uv run $(PYTHON) -m $(SRC)


debug:
    uv run $(PYTHON) -m pdb -m $(SRC)

clean:
    rm -rf __pycache__ .mypy_cache .ruff_cache .pytest_cache dist/ *.egg-info
    find . -type f -name "*.pyc" -delete

lint:
    flake8 .
	mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	flake8 .
	mypy . --strict

.PHONY: install run debug clean lint lint-strict all