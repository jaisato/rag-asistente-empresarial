import pytest
from pypdf.errors import DependencyError

from app.core.loaders import DocumentParseError, extract_text


def test_txt_utf8_se_lee_tal_cual():
    assert extract_text("a.txt", "Política de teletrabajo: año".encode()) == (
        "Política de teletrabajo: año"
    )


def test_txt_utf8_con_bom_no_deja_el_bom():
    assert extract_text("a.md", b"\xef\xbb\xbf# T\xc3\xadtulo") == "# Título"


def test_txt_windows_1252_conserva_tildes_y_enies():
    contenido = "Política de compañía: el año fiscal".encode("cp1252")
    assert extract_text("antiguo.txt", contenido) == "Política de compañía: el año fiscal"


def test_pdf_con_error_no_envuelto_por_pypdf_es_parse_error(monkeypatch):
    pypdf = pytest.importorskip("pypdf")

    class _Roto:
        def __init__(self, *_args, **_kwargs):
            raise KeyError("/Root")

    monkeypatch.setattr(pypdf, "PdfReader", _Roto)
    with pytest.raises(DocumentParseError, match="KeyError"):
        extract_text("roto.pdf", b"%PDF-1.4")


@pytest.mark.parametrize(
    "excepcion",
    [
        # No heredan de PyPdfError ni estaban en la lista de antes: acababan en un 500.
        DependencyError,  # falta cryptography (AES), jbig2dec, brotli...
        NotImplementedError,  # cifrado V=... o filtro que pypdf no implementa
        AssertionError,
        ZeroDivisionError,
    ],
    ids=lambda exc: exc.__name__,
)
def test_pdf_con_cualquier_fallo_del_parser_es_parse_error(monkeypatch, excepcion):
    pypdf = pytest.importorskip("pypdf")

    class _Roto:
        def __init__(self, *_args, **_kwargs):
            raise excepcion("fallo del parser")

    monkeypatch.setattr(pypdf, "PdfReader", _Roto)
    with pytest.raises(DocumentParseError, match=excepcion.__name__):
        extract_text("roto.pdf", b"%PDF-1.4")


def test_txt_utf8_con_un_byte_invalido_no_se_lee_como_cp1252():
    from app.core.loaders import extract_text

    contenido = "Política de compañía: el año fiscal".encode() + b" \xff fin"
    # Antes todo el fichero pasaba a cp1252: «PolÃ­tica de compaÃ±Ã­a...».
    assert extract_text("doc.txt", contenido) == "Política de compañía: el año fiscal \ufffd fin"


def test_txt_con_bom_utf8_y_un_byte_invalido_sigue_siendo_utf8():
    contenido = b"\xef\xbb\xbf" + "El año empieza en enero.".encode() + b"\xff"
    # Con tantos bytes invalidos como caracteres no ASCII validos caia a cp1252 pese
    # al BOM: «ï»¿El aÃ±o empieza en enero.ÿ» (mojibake y el BOM a la vista).
    assert extract_text("doc.txt", contenido) == "El año empieza en enero.\ufffd"


@pytest.mark.parametrize("codificacion", ["utf-16", "utf-16-le", "utf-16-be"])
def test_txt_utf16_con_o_sin_bom_se_lee_como_texto(codificacion):
    texto = "Política de teletrabajo: dos días por semana y señal de la compañía."
    # utf-16 lleva BOM (Bloc de notas "Unicode", Out-File de PowerShell 5); las otras no.
    # Antes se leia como Windows-1252: «ÿþP\x00o\x00l\x00í\x00t\x00...».
    assert extract_text("politica.txt", texto.encode(codificacion)) == texto
