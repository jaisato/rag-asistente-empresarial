"""Extraccion de texto de los formatos soportados (.txt, .md, .pdf)."""

from __future__ import annotations

import codecs
import io
from pathlib import Path


class UnsupportedFormatError(ValueError):
    pass


class DocumentParseError(ValueError):
    """El fichero tiene una extension soportada pero su contenido no se puede leer."""


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def is_supported(filename: str) -> bool:
    """Indica si la extension de `filename` esta soportada.

    Se consulta ANTES de leer el cuerpo de la peticion: rechazar un .exe de 20 MB
    no deberia costar leerlo entero primero.
    """
    return Path(filename).suffix.lower() in SUPPORTED_EXTENSIONS


def unsupported_error(filename: str) -> UnsupportedFormatError:
    ext = Path(filename).suffix.lower()
    return UnsupportedFormatError(
        f"Formato no soportado: {ext or filename}. Soportados: {sorted(SUPPORTED_EXTENSIONS)}"
    )


def extract_text(filename: str, content: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext in {".txt", ".md"}:
        return _decode_text(content)
    if ext == ".pdf":
        return _extract_pdf(content)
    raise unsupported_error(filename)


def _utf16_encoding(content: bytes) -> str | None:
    """Codificacion UTF-16 de `content` si lo es, o None.

    Con BOM (Bloc de notas "Unicode", `Out-File` de PowerShell 5, exportaciones de
    Excel a "Texto Unicode") se usa la marca. Sin BOM (iconv, .NET, SQL Server) se
    reconoce por los NUL: en texto de alfabeto latino el byte alto de casi todos los
    caracteres es 0, y ni UTF-8 ni Windows-1252 llevan NUL en un texto.
    shortcut: sin BOM solo se detecta texto de alfabeto latino; otros necesitan la marca.
    """
    if content.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    sample = content[:4096]
    pairs = len(sample) // 2
    for high, encoding in ((1, "utf-16-le"), (0, "utf-16-be")):
        if sample[high::2].count(0) > pairs // 2 and sample[1 - high :: 2].count(0) * 10 < pairs:
            return encoding
    return None


def _decode_text(content: bytes) -> str:
    """UTF-16 (con o sin BOM), UTF-8 (con o sin BOM) y, si no lo es, Windows-1252.

    Un UTF-16 se leia como Windows-1252: cada caracter salia seguido de un NUL
    («P\\x00o\\x00l\\x00í\\x00...», con «ÿþ» delante si llevaba BOM). Ese texto se
    indexaba tal cual, la busqueda no encontraba nada en el y el snippet de las
    fuentes salia ilegible.

    Con `decode("utf-8", errors="replace")` un .txt guardado en Windows-1252 /
    Latin-1 -lo habitual en documentos internos antiguos en espanol- perdia cada
    tilde y cada enie («política» -> «pol�tica»): el texto indexado ya no
    coincidia con las preguntas. El BOM de UTF-8 tampoco debe acabar en el
    primer fragmento.

    Un UTF-8 con algun byte suelto invalido (ficheros concatenados, una copia
    truncada) se sigue leyendo como UTF-8 y solo se sustituye ese byte: antes se
    reinterpretaba entero como Windows-1252 y cada tilde valida pasaba a ser
    mojibake («política» -> «polÃ­tica»). Se usa Windows-1252 cuando los
    caracteres no ASCII validos no superan a los invalidos, salvo que el fichero
    empiece por el BOM de UTF-8: esa marca lo declara UTF-8 y no se reinterpreta.
    """
    utf16 = _utf16_encoding(content)
    if utf16 is not None:
        return content.decode(utf16, errors="replace")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    as_utf8 = content.decode("utf-8-sig", errors="replace")
    if content.startswith(b"\xef\xbb\xbf"):
        return as_utf8
    invalid = as_utf8.count("\ufffd")
    valid_non_ascii = sum(1 for ch in as_utf8 if ord(ch) > 127) - invalid
    if valid_non_ascii > invalid:
        return as_utf8
    return content.decode("cp1252", errors="replace")


def _extract_pdf(content: bytes) -> str:
    from pypdf import PdfReader  # import perezoso
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
    except PyPdfError as exc:  # PDF corrupto, truncado o cifrado
        raise DocumentParseError(f"PDF no valido o ilegible: {exc}") from exc
    except Exception as exc:
        # pypdf no envuelve todos sus fallos con un PDF malformado o no soportado:
        # KeyError/TypeError/RecursionError de diccionarios rotos, NotImplementedError
        # de un cifrado o filtro que no implementa, AssertionError, ZeroDivisionError...
        # y DependencyError (no hereda de PyPdfError) si falta una dependencia opcional,
        # como cryptography para los PDF cifrados con AES. La lista cerrada de antes
        # dejaba escapar esos casos como un 500: cualquier fallo del parser con el
        # fichero de un usuario es un 422.
        raise DocumentParseError(f"PDF no valido o ilegible ({type(exc).__name__})") from exc
    return "\n\n".join(pages)
