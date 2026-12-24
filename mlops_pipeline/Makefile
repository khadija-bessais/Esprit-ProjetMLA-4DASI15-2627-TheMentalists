PYTHON ?= python
IMAGE ?= breast-cancer-api

.PHONY: install lint security test train evaluate pipeline serve mlflow docker-build docker-run

install:
	$(PYTHON) -m pip install -r requirements-dev.txt

lint:
	$(PYTHON) -m flake8

security:
	$(PYTHON) -m bandit -q main.py model_pipeline.py tracking.py app.py

test:
	$(PYTHON) -m pytest -q

train:
	$(PYTHON) main.py --step train

evaluate:
	$(PYTHON) main.py --step evaluate

pipeline:
	$(PYTHON) main.py --step all

serve:
	$(PYTHON) -m uvicorn app:app --port 8000

mlflow:
	$(PYTHON) -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

docker-build:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm -p 127.0.0.1:8000:8000 $(IMAGE)
