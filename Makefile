.PHONY: test lint sim exp setup-demo demo web video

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

# The demo needs the visual classifier's torch/torchvision (optional extra);
# without it every box stays unclassified. First time: `make setup-demo`.
setup-demo:
	uv sync --extra video-classifier

demo:
	uv run --extra video-classifier python -m uvicorn airews.stream.app:app --host 127.0.0.1 --port 8000 --reload

web:
	@echo "Open http://127.0.0.1:8000 in your browser after running 'make demo'"

video:
	@test -n "$(VIDEO)" || (echo "usage: make video VIDEO=path/to/video.mp4" && exit 1)
	uv run --extra video-classifier python -m uvicorn airews.stream.app:app --host 127.0.0.1 --port 8000
