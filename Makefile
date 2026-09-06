SRCS_PATH = src
#LLM_CACHE = ~/goinfre/.llm_cache

all: install run

install:
	uv sync

run:
	@echo "Running the LLM Function Calling Engine..."
	uv run python -m src

debug:
	uv run python -m pdb -c continue -m src

processing:
	@echo "Running the LLM Function Calling Engine in processing mode..."
	uv run python -m src --debug

lint:
	uv run -m flake8 $(SRCS_PATH)
	uv run -m mypy $(SRCS_PATH) --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run mypy $(SRCS_PATH) --strict
	uv run flake8 $(SRCS_PATH)

clean:
	rm -rf .pytest_cache .mypy_cache __pycache__ src/__pycache__
	rm -rf data/output/*.json

fclean: clean
	rm -rf .venv

.PHONY: all install run debug lint lint-strict clean fclean