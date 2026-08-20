all: install run

install:
	uv sync

run:
	@echo "Running the LLM Function Calling Engine..."
	uv run python -m src

debug:
	uv run python -m pdb -c continue -m src

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run mypy . --strict
	uv run flake8 .

clean:
	rm -rf .pytest_cache .mypy_cache __pycache__ src/__pycache__
	rm -rf data/output/*.json
	rm -rf .venv

.PHONY: all install run debug lint lint-strict clean