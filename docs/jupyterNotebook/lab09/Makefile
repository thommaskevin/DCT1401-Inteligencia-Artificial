# Atalhos:  make train | make test | make arq1 | make arq2 | make arq3
train:
	python training/train.py
test:
	cd arq2_camadas && pytest -v
arq1:
	uvicorn arq1_minima.main:app --reload --port 8001
arq2:
	cd arq2_camadas && uvicorn app.main:app --reload --port 8000
arq3:
	cd arq3_microservicos && docker compose up --build
