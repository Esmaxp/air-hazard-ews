.PHONY: test lint sim exp demo web video

test:
	uv run python -m pytest -q

lint:
	uv run python -m ruff check .

sim:
	@echo "make sim: not implemented yet (Step 1, CONFIG=$(CONFIG))"
	@exit 1

exp:
	@echo "make exp: not implemented yet (Step 1, ID=$(ID))"
	@exit 1

demo:
	@echo "make demo: not implemented yet (Step 1 mini demo, Step 4 live)"
	@exit 1

web:
	@echo "make web: not implemented yet (Step 1)"
	@exit 1

video:
	@echo "make video: not implemented yet (Step 5, VIDEO=$(VIDEO))"
	@exit 1
