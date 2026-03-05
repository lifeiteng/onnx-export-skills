.PHONY: format format-check lint

format:
	ruff format .
	ruff check . --fix

format-check:
	ruff format . --check
	ruff check .

lint: format-check
