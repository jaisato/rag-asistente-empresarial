.PHONY: install lint test run up down logs ingest demo

install:            ## Instala dependencias de desarrollo
	pip install -r requirements-dev.txt

lint:               ## Linter
	ruff check .

test:               ## Tests automatizados
	pytest -v

run:                ## API local sin Docker (backends ligeros)
	RAG_EMBEDDING_BACKEND=hashing RAG_VECTOR_BACKEND=memory RAG_LLM_BACKEND=extractive \
	PYTHONPATH=src uvicorn app.main:app --reload --port 8000

up:                 ## Levanta el stack local con Docker
	docker compose up --build -d

down:               ## Para el stack local
	docker compose down

logs:               ## Logs del stack local
	docker compose logs -f --tail 100

ingest:             ## Indexa los documentos de ejemplo
	python scripts/ingest.py --api http://localhost:8000 --dir data/samples

demo: up            ## Stack + ingesta + pregunta de ejemplo
	sleep 8 && $(MAKE) ingest
	curl -s -X POST http://localhost:8000/ask -H 'Content-Type: application/json' \
	  -d '{"question": "¿Cuántos días presenciales exige la política de teletrabajo?"}' | python -m json.tool
