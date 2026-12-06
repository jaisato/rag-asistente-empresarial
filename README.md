# 🧠 RAG Asistente Empresarial

Asistente de conocimiento interno basado en **RAG (Retrieval-Augmented Generation)**: los empleados preguntan en lenguaje natural y el sistema responde **citando la documentación interna** (políticas de RRHH, manuales, onboarding, procedimientos), sin inventar información.

> **Por qué este proyecto**: el perfil *AI Engineer (LLM)* es el de mayor crecimiento en España (+340 % de ofertas desde 2024) y la arquitectura RAG aparece en ~65 % de las ofertas de LLM aplicado. Este proyecto cubre exactamente ese stack: FastAPI, base de datos vectorial, embeddings, orquestación de LLM y despliegue productivo.

---

## ✨ Qué hace

- **Ingesta de documentos** (`.pdf`, `.md`, `.txt`) vía API: extracción de texto → *chunking* con solape → embeddings → indexado vectorial.
- **Preguntas y respuestas con citas**: recuperación semántica top-k en Qdrant + generación con LLM, devolviendo siempre las fuentes usadas (documento, fragmento y score).
- **Backends conmutables por configuración** (patrón *ports & adapters*), sin tocar código:

| Componente | Desarrollo / tests | Producción |
|---|---|---|
| Embeddings | `hashing` (determinista, offline) | `fastembed` (ONNX multilingüe) |
| Vector store | `memory` | `qdrant` |
| LLM | `extractive` (sin GPU ni claves) | `ollama` (local) u `openai` (API compatible) |

Esta separación permite que los **tests sean rápidos y deterministas** y que el mismo código sirva desde un portátil sin GPU hasta un servidor con Ollama.

## 🏗️ Arquitectura

```
                 ┌──────────────────────────── API FastAPI ───────────────────────────┐
 POST /ingest ──▶│ loaders (pdf/md/txt) ─▶ chunking ─▶ Embedder ─▶ VectorStore.upsert │
 POST /ask ─────▶│ Embedder(query) ─▶ VectorStore.search(top-k) ─▶ prompt ─▶ LLM      │──▶ respuesta + citas
                 └────────────────────────────────────────────────────────────────────┘
                          │                        │                     │
                    fastembed (ONNX)          Qdrant (HNSW)      Ollama / OpenAI / extractivo
```

```
src/app/
├── main.py            # App-factory FastAPI + lifespan
├── config.py          # Settings 12-factor (prefijo RAG_)
├── schemas.py         # Contratos Pydantic de la API
├── api/routes.py      # /health /stats /ingest /ask
└── core/
    ├── loaders.py     # Extracción de texto por formato
    ├── chunking.py    # Troceado con solape que respeta párrafos
    ├── embeddings.py  # HashingEmbedder | FastEmbedEmbedder
    ├── vectorstore.py # InMemoryStore | QdrantStore
    ├── llm.py         # ExtractiveLLM | OllamaLLM | OpenAICompatLLM
    └── rag.py         # Servicio RAG (orquestación + prompt con citas)
```

## 🚀 Arranque local con Docker

Requisitos: Docker y Docker Compose.

```bash
cp .env.example .env        # opcional en local
docker compose up --build -d
```

Servicios levantados:

| Servicio | URL | Descripción |
|---|---|---|
| API | http://localhost:8000 (docs en `/docs`) | FastAPI |
| Qdrant | http://localhost:6333/dashboard | Base vectorial |
| Ollama *(opcional)* | http://localhost:11434 | LLM local |

Indexa los documentos de ejemplo y pregunta:

```bash
python scripts/ingest.py --api http://localhost:8000 --dir data/samples

curl -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "¿Cuántos días presenciales exige la política de teletrabajo?"}'
```

El nombre con el que se indexa cada documento es su ruta relativa al directorio (`rrhh/readme.md`): esa ruta es su identidad en el índice, así que volver a ingerirlo reemplaza sus chunks (también si la versión nueva tiene menos) y dos ficheros homónimos de carpetas distintas no se pisan. Por la API (`POST /ingest`) la identidad es el `filename` que envíes. Si la API rechaza un fichero por su contenido (413, 415 o 422: tamaño, formato o PDF ilegible), el script lo indica y sigue con el resto, y termina con error si alguno no se indexó; un fallo que afecta a todos (API key, Qdrant caído) lo corta.

Respuesta (ejemplo):

```json
{
  "answer": "Se requieren dos días presenciales por semana (martes y jueves) [1].",
  "sources": [{"document": "politica_teletrabajo.md", "chunk_index": 1, "score": 0.83, "snippet": "..."}],
  "llm_backend": "extractive"
}
```

**Usar un LLM real en local** (requiere ~4 GB de RAM para el modelo):

```bash
docker compose --profile llm up -d
docker compose exec ollama ollama pull llama3.2:3b
RAG_LLM_BACKEND=ollama docker compose up -d api
```

O con una API compatible OpenAI: `RAG_LLM_BACKEND=openai RAG_OPENAI_API_KEY=sk-... docker compose up -d api`.

Sin Docker (modo ligero para desarrollo): `make install && make run`.

## ⚙️ Configuración (variables de entorno)

| Variable | Por defecto | Descripción |
|---|---|---|
| `RAG_EMBEDDING_BACKEND` | `hashing` | `hashing` \| `fastembed` |
| `RAG_EMBEDDING_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` | Modelo fastembed (384 dim) |
| `RAG_VECTOR_BACKEND` | `memory` | `memory` \| `qdrant` |
| `RAG_QDRANT_URL` | `http://qdrant:6333` | URL de Qdrant |
| `RAG_LLM_BACKEND` | `extractive` | `extractive` \| `ollama` \| `openai` |
| `RAG_OLLAMA_MODEL` | `llama3.2:3b` | Modelo de Ollama |
| `RAG_OPENAI_API_KEY` | — | Clave para backend `openai` |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `800` / `120` | Parámetros de chunking |
| `RAG_TOP_K` | `4` | Fragmentos recuperados por pregunta |
| `RAG_MAX_UPLOAD_MB` | `20` | Tamaño máximo del fichero de `/ingest`. El cuerpo se corta al recibirlo (413), antes de parsear el multipart y de comprobar la API key; el resto de rutas admite como mucho 1 MiB |

## ✅ Tests automatizados

```bash
make install && make test     # o: pytest -v
```

Cobertura funcional: chunking (límites, solape, índices), embeddings (dimensión, determinismo, norma L2, similitud relativa), vector store (orden por score, top-k), servicio RAG end-to-end (la fuente correcta gana) y API completa (ingesta→pregunta, errores 413/415/422). Los tests usan los backends `hashing/memory/extractive`: **no necesitan red, GPU ni servicios externos**, por lo que corren igual en local y en CI.

## 🔁 CI/CD (GitHub Actions)

- **`ci.yml`** — en cada push/PR invoca el workflow reutilizable [`python-ci`](https://github.com/jaisato/.github/blob/main/.github/workflows/python-ci.yml) de `jaisato/.github`: `ruff` + `pytest` + build de validación de la imagen Docker (con caché de capas en GHA). El fichero solo contiene las entradas propias del repo (versión de Python, comando de instalación, flags).
- **`deploy.yml`** — al crear un tag `vX.Y.Z`: construye la imagen, la publica en **GHCR** (`ghcr.io/<owner>/rag-asistente-empresarial` con tags `semver`, `sha` y `latest`), levanta un túnel **WireGuard** hacia la red privada, entra por SSH al VPS de **netcup** y ejecuta `deploy/scripts/deploy.sh` (pull + up + smoke test + registro de tag para rollback).

## 🏭 Despliegue a producción (VPS netcup + VPN privada)

Resumen del flujo (guía completa paso a paso en [`deploy/DESPLIEGUE_NETCUP.md`](deploy/DESPLIEGUE_NETCUP.md)):

1. **Aprovisionar el VPS una vez**: `bash deploy/scripts/setup-vps.sh` (Docker, `ufw` con solo SSH+WireGuard expuestos, `fail2ban`, usuario `deploy`, servidor WireGuard `wg0` en `10.8.0.1/24`).
2. **Dar de alta peers de la VPN** (tu portátil y el runner de CI) en `wg0.conf`.
3. **Login GHCR en el VPS**: `echo $PAT | docker login ghcr.io -u <usuario> --password-stdin` (scope `read:packages`).
4. **Primera instalación**: clonar el repo en `/opt/rag-asistente-empresarial`, `cp .env.example .env`, definir en él `RAG_API_KEY` (p. ej. `openssl rand -hex 32`; sin ella el stack de producción no arranca) y `TAG=latest ./deploy/scripts/deploy.sh`.
5. **Configurar secretos** en GitHub: `WG_CONFIG`, `DEPLOY_HOST` (IP VPN, p. ej. `10.8.0.1`), `DEPLOY_USER`, `DEPLOY_SSH_KEY`.
6. **Desplegar**: `git tag v1.0.0 && git push --tags`. Rollback: `TAG=$(cat .last_tag) ./deploy/scripts/deploy.sh`.

En producción la API queda **solo accesible dentro de la VPN**, detrás de Caddy con TLS. El stack productivo (`docker-compose.prod.yml`) fija imagen por tag, límites de memoria, rotación de logs y `restart: unless-stopped`.

## 🔐 Seguridad y buenas prácticas aplicadas

- Contenedor **non-root** (uid 10001), imagen multi-stage `python:3.12-slim`, healthcheck integrado.
- Validación estricta de entradas (tamaño máximo de fichero, formatos permitidos, longitud de pregunta).
- El prompt obliga al LLM a **responder solo con el contexto** y a citar fuentes → mitiga alucinaciones.
- Secretos fuera del repositorio (GitHub Secrets + `.env` con permisos 600 en el VPS).
- Logging estructurado JSON listo para agregadores (Loki, ELK...).

## 🗺️ Posibles extensiones

Re-ranking con cross-encoder, búsqueda híbrida (BM25 + vectorial), evaluación automática con RAGAS, autenticación OIDC, streaming de respuestas (SSE) y feedback de usuarios para mejora continua.

---
*Proyecto de portfolio orientado al rol de **AI Engineer / GenAI Engineer**. Licencia MIT.*
