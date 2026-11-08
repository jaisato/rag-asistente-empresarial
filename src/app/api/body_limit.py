"""Limite de tamano del cuerpo de la peticion, aplicado antes de que FastAPI lo lea.

FastAPI parsea el multipart de /ingest (y vuelca el fichero a un temporal en disco)
antes de resolver las dependencias de la ruta, incluida `require_api_key`: sin este
middleware, cualquiera -con o sin API key- podia subir un fichero de varios GB, que
se recibia y se escribia entero en el disco del contenedor antes del 401 o del 413
de la propia ruta. Aqui se corta por la cabecera Content-Length y, si no la hay
(transfer-encoding chunked), contando los bytes a medida que llegan.
"""

from __future__ import annotations

from collections.abc import Mapping

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Margen para el framing del multipart (boundary, cabeceras de cada parte...).
MULTIPART_OVERHEAD_BYTES = 64 * 1024
# Resto de rutas: /ask recibe un JSON de unos pocos KB.
DEFAULT_MAX_BODY_BYTES = 1024 * 1024


def _declared_length(scope: Scope) -> int | None:
    for name, value in scope.get("headers", []):
        if name == b"content-length":
            try:
                return int(value)
            except ValueError:
                return None
    return None


class BodySizeLimitMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        *,
        path_limits: Mapping[str, int],
        default_max_bytes: int = DEFAULT_MAX_BODY_BYTES,
    ) -> None:
        self.app = app
        self.path_limits = dict(path_limits)
        self.default_max_bytes = default_max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = self.path_limits.get(scope["path"], self.default_max_bytes)
        detail = f"Cuerpo de la peticion mayor que el limite ({limit} bytes)"
        declared = _declared_length(scope)
        if declared is not None and declared > limit:
            await JSONResponse({"detail": detail}, status_code=413)(scope, receive, send)
            return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    # FastAPI relanza las HTTPException que salen de la lectura del
                    # cuerpo (no las convierte en un 400) y Starlette las responde.
                    raise HTTPException(status_code=413, detail=detail)
            return message

        await self.app(scope, limited_receive, send)
