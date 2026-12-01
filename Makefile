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
	uv run python -m uvicorn airews.stream.app:app --host 127.0.0.1 --port 8000 --reload

web:
	@echo "Open http://127.0.0.1:8000 in your browser after running 'make demo'"

video:
	@test -n "$(VIDEO)" || (echo "usage: make video VIDEO=path/to/video.mp4" && exit 1)
	uv run python -m uvicorn airews.stream.app:app --host 127.0.0.1 --port 8000
