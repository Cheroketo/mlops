.PHONY: mlflow app train lint test

mlflow:
	.venv/bin/mlflow server --host 127.0.0.1 --port 5001 --backend-store-uri sqlite:///mlflow_kirov.db

app:
	MLFLOW_TRACKING_URI=http://127.0.0.1:5001 .venv/bin/python service/app.py -m mlflow_champion

train:
	MLFLOW_TRACKING_URI=http://127.0.0.1:5001 .venv/bin/python train.py

lint:
	.venv/bin/python -m ruff check .

test:
	.venv/bin/python -m pytest -v