"""deploy/scripts/deploy.sh con `docker` y `curl` falsos: que tag despliega y cual registra."""

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# Un servicio "api" sano o que se cae al arrancar, segun DOCKER_STATE.
FAKE_DOCKER = """#!/usr/bin/env bash
echo "TAG=${TAG:-} $*" >> "$DOCKER_LOG"
case "$*" in
  *"config --services"*) echo api ;;
  *"ps -aq"*) echo c1 ;;
  inspect*) echo "c1 api $DOCKER_STATE" ;;
esac
exit 0
"""


def _ejecutable(path: Path, contenido: str) -> None:
    path.write_text(contenido, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


@pytest.fixture()
def despliegue(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("hace falta bash")
    proyecto = tmp_path / "proyecto"
    (proyecto / "deploy" / "scripts").mkdir(parents=True)
    shutil.copy(REPO / "deploy" / "scripts" / "deploy.sh", proyecto / "deploy" / "scripts")
    # El .env de produccion sale de .env.example, que trae TAG=latest.
    shutil.copy(REPO / ".env.example", proyecto / ".env")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _ejecutable(bin_dir / "docker", FAKE_DOCKER)
    _ejecutable(bin_dir / "curl", "#!/usr/bin/env bash\nexit 0\n")
    log = tmp_path / "docker.log"

    def ejecutar(tag=None, estado="running 0 0 healthy"):
        env = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "DOCKER_LOG": str(log),
            "DOCKER_STATE": estado,
        }
        if tag is not None:
            env["TAG"] = tag
        log.write_text("", encoding="utf-8")
        resultado = subprocess.run(
            ["bash", str(proyecto / "deploy" / "scripts" / "deploy.sh")],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        return resultado, log.read_text(encoding="utf-8").splitlines()

    return proyecto, ejecutar


def test_el_tag_pedido_manda_sobre_el_del_env(despliegue):
    proyecto, ejecutar = despliegue
    resultado, llamadas = ejecutar(tag="v1.2.0")

    assert resultado.returncode == 0, resultado.stderr
    up = [linea for linea in llamadas if "up -d" in linea]
    assert up == ["TAG=v1.2.0 compose -f docker-compose.prod.yml up -d --remove-orphans"]
    assert (proyecto / ".last_tag").read_text(encoding="utf-8").strip() == "v1.2.0"


def test_sin_tag_pedido_usa_el_del_env(despliegue):
    proyecto, ejecutar = despliegue
    env = proyecto / ".env"
    env.write_text(env.read_text(encoding="utf-8").replace("TAG=latest", "TAG=v1.1.0"))

    resultado, _ = ejecutar()

    assert resultado.returncode == 0, resultado.stderr
    assert (proyecto / ".last_tag").read_text(encoding="utf-8").strip() == "v1.1.0"


def test_un_despliegue_fallido_vuelve_al_tag_anterior(despliegue):
    proyecto, ejecutar = despliegue
    assert ejecutar(tag="v1.1.0")[0].returncode == 0

    resultado, llamadas = ejecutar(tag="v1.2.0", estado="exited 1 0 none")

    assert resultado.returncode == 1
    up = [linea for linea in llamadas if "up -d" in linea]
    assert up == [
        "TAG=v1.2.0 compose -f docker-compose.prod.yml up -d --remove-orphans",
        "TAG=v1.1.0 compose -f docker-compose.prod.yml up -d",
    ]
    assert (proyecto / ".last_tag").read_text(encoding="utf-8").strip() == "v1.1.0"


def test_el_env_no_puede_cambiar_el_tag_pedido(despliegue):
    # REQUESTED_TAG es la variable interna de deploy.sh: un .env que la definiera
    # desplegaba su valor en lugar del tag pedido. Ahora el script aborta sin tocar Docker.
    proyecto, ejecutar = despliegue
    with (proyecto / ".env").open("a", encoding="utf-8") as env:
        env.write("\nREQUESTED_TAG=v6.6.6\n")

    resultado, llamadas = ejecutar(tag="v1.2.0")

    assert resultado.returncode != 0
    assert llamadas == []
    assert not (proyecto / ".last_tag").exists()
