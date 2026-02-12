.PHONY: install dev test lint api dashboard docker clean

# Install the package
install:
	pip install -e .

# Install with all dev dependencies
dev:
	pip install -e ".[all]"

# Run tests
test:
	python -m pytest tests/ -v --tb=short

# Run tests with coverage
coverage:
	python -m pytest tests/ --cov=agentbreeding --cov-report=html

# Lint and format
lint:
	ruff check agentbreeding/ tests/
	ruff format agentbreeding/ tests/

# Start API server
api:
	uvicorn agentbreeding.api.app:app --reload --port 8000

# Start dashboard
dashboard:
	streamlit run dashboard/app.py --server.port 8501

# Docker compose up
docker:
	docker compose up -d

# Docker compose down
docker-down:
	docker compose down

# Clean build artifacts
clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache .mypy_cache htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} +
