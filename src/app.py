"""Aplicación local para probar el modelo desde el navegador (sin instalar nada).

Se abre con doble clic en `ProbarModelo.bat`, o desde la terminal:
    python -m src.app

Cómo funciona:
  - Un servidor web mínimo (biblioteca estándar de Python) que escucha SOLO en esta PC (127.0.0.1).
  - Los 5 modelos Swin-T de la validación cruzada se cargan una sola vez y quedan en memoria,
    así que cada foto tarda menos de un segundo.
  - El preprocesamiento es el mismo de val/test (recorte cuadrado central + normalización).
No entrena ni guarda nada: las fotos no salen de la computadora.
"""
import base64
import io
import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse
from urllib.request import urlopen

import pandas as pd
import torch
from PIL import Image

from .models import build_model, get_norm
from .predict import CLASSES, abrir
from .transforms import CenterSquare, get_eval_tf
from .utils import MODELS_DIR, RESULTS_DIR, ROOT, get_device

PUERTO = 8764              # + versión: la 1 usa 8765 y la 2 usa 8766 (se pueden abrir las dos a la vez)
MAX_MB = 25                 # tamaño máximo de una foto
UMBRAL = 0.90               # por debajo de esta confianza la app responde "no estoy seguro"
MODELO = "swin_t"


def elegir_version():
    """Versión 2 (9 clases) solo si cumplió los criterios fijados antes de entrenar (results/v2_decision.json).

    Se puede forzar con la variable de entorno APP_VERSION=1 o 2.
    """
    forzada = os.environ.get("APP_VERSION")
    decision = RESULTS_DIR / "v2_decision.json"
    usar2 = decision.exists() and json.load(open(decision))["usar_v2"]
    if forzada in {"1", "2"}:
        usar2 = forzada == "2"
    usar2 = usar2 and all((MODELS_DIR / f"swin_t_v2_cv_fold{k}.pt").exists() for k in range(5))
    return (2, "swin_t_v2", CLASSES + ["Otro"]) if usar2 else (1, "swin_t_baseline", CLASSES)


VERSION, RUN, CLASES = elegir_version()

# Nombre en español y cómo se ve en las fotos del dataset
INFO = {
    "Anthracnose": ("Antracnosis", "Manchas oscuras o marrones en la hoja."),
    "Bacterial Canker": ("Cancro bacteriano", "Lesiones oscuras y bordes irregulares."),
    "Cutting Weevil": ("Gorgojo cortador", "Hojas cortadas cerca de la base."),
    "Die Back": ("Muerte regresiva", "Hojas secas, marrones y enrolladas."),
    "Gall Midge": ("Mosquito de las agallas", "Bultos (agallas) sobre la hoja."),
    "Healthy": ("Hoja sana", "Verde, sin manchas ni bultos."),
    "Powdery Mildew": ("Oídio", "Polvo blanquecino sobre la hoja."),
    "Sooty Mould": ("Fumagina", "Capa oscura, como hollín, sobre la hoja."),
    "Otro": ("No la reconozco", "No se parece a las hojas de mango del dataset: puede ser otra planta, un objeto o una hoja de mango fotografiada en el campo."),
}
# Fotos de internet para mostrar el límite del modelo (créditos en externo/fuentes.csv)
EXTERNAS = ["fotos/Gall Midge/i055.jpg", "fotos/Bacterial Canker/c004.jpg", "fotos/Healthy/c073.jpg"]


class Clasificador:
    """Los 5 modelos Swin-T (uno por fold) en memoria; la respuesta es el promedio de sus probabilidades."""

    def __init__(self):
        self.device = get_device()
        mean, std = get_norm(MODELO)
        self.tf = get_eval_tf(mean=mean, std=std)
        self.modelos = []
        for k in range(5):
            m = build_model(MODELO, num_classes=len(CLASES), pretrained=False)
            m.load_state_dict(torch.load(MODELS_DIR / f"{RUN}_cv_fold{k}.pt", map_location="cpu"))
            self.modelos.append(m.to(self.device).eval())
        self.lock = threading.Lock()          # una foto a la vez en la GPU

    @torch.no_grad()
    def predecir(self, img):
        x = self.tf(img)[None].to(self.device)
        with self.lock, torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
            salidas = [m(x) for m in self.modelos]
        return torch.stack([s.float().softmax(1)[0] for s in salidas]).mean(0).cpu().numpy()


def ejemplos():
    """Fotos que se ofrecen con un clic: {id: datos}. Solo se sirven archivos de esta lista."""
    out = {}
    for p in sorted((ROOT / "demo").glob("*.jpg")):
        out[f"demo/{p.name}"] = {"archivo": p, "grupo": "test", "real": p.stem, "credito": "Mango Leaf Disease Dataset"}
    creditos = ROOT / "demo" / "otros" / "creditos.json"
    if creditos.exists():                                 # imágenes que no son hojas de mango
        for nombre, credito in json.load(open(creditos, encoding="utf-8")).items():
            p = ROOT / "demo" / "otros" / nombre
            if p.exists():
                out[f"otros/{nombre}"] = {"archivo": p, "grupo": "otros", "real": "Otro", "credito": credito}
    csv = ROOT / "externo" / "fuentes.csv"
    if csv.exists():
        f = pd.read_csv(csv).set_index("path")
        for ruta in EXTERNAS:
            p = ROOT / "externo" / ruta
            if p.exists() and ruta in f.index:
                out[f"externo/{p.name}"] = {"archivo": p, "grupo": "internet", "real": f.label[ruta],
                                            "credito": f"{f.autor[ruta]}, {f.licencia[ruta]} ({f.fuente[ruta]})"}
    return out


ESTADO = {"listo": False, "error": "", "equipo": ""}
EJEMPLOS = ejemplos()
clf = None


def cargar_modelo():
    """Se ejecuta en segundo plano para que la página abra enseguida."""
    global clf
    try:
        nuevo = Clasificador()
        nuevo.predecir(Image.new("RGB", (224, 224)))      # primera pasada: deja la GPU lista
        clf = nuevo
        nombre = torch.cuda.get_device_name(0) if nuevo.device.type == "cuda" else "CPU"
        ESTADO.update(listo=True, equipo=nombre)
        print(f"Modelo listo en {nombre}")
    except Exception as e:                                # p. ej. falta un checkpoint
        ESTADO["error"] = f"{type(e).__name__}: {e}"
        print("No se pudo cargar el modelo:", ESTADO["error"])


def responder(img):
    """Predicción de una foto en el formato que espera la página."""
    p = clf.predecir(img)
    orden = p.argsort()[::-1]
    png = io.BytesIO()
    CenterSquare(224)(img).save(png, "PNG")               # lo que realmente ve el modelo
    return {
        "segura": bool(p.max() >= UMBRAL),
        "umbral": UMBRAL,
        "recorte": "data:image/png;base64," + base64.b64encode(png.getvalue()).decode(),
        "clases": [{"clase": CLASES[k], "es": INFO[CLASES[k]][0], "pista": INFO[CLASES[k]][1], "p": float(p[k])}
                   for k in orden],
    }


class Pagina(BaseHTTPRequestHandler):
    def log_message(self, *_):                            # sin ruido en la consola
        pass

    def enviar(self, cuerpo, tipo="application/json; charset=utf-8", codigo=200):
        if not isinstance(cuerpo, bytes):
            cuerpo = json.dumps(cuerpo, ensure_ascii=False).encode()
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(cuerpo)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(cuerpo)

    def es_local(self):
        """Rechaza peticiones que no vengan de esta misma página (otra web abierta en el navegador)."""
        host = self.headers.get("Host", "")
        origen = self.headers.get("Origin")
        permitidos = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        return host in permitidos and (origen is None or urlparse(origen).netloc in permitidos)

    def do_GET(self):
        if not self.es_local():
            return self.enviar({"error": "no permitido"}, codigo=403)
        ruta = unquote(urlparse(self.path).path)
        if ruta == "/":
            return self.enviar((ROOT / "src" / "app.html").read_bytes(), "text/html; charset=utf-8")
        if ruta == "/estado":
            lista = [{"id": i, "grupo": e["grupo"], "real": e["real"], "real_es": "No es mango" if e["real"] == "Otro" else INFO[e["real"]][0], "credito": e["credito"]}
                     for i, e in EJEMPLOS.items()]
            return self.enviar({**ESTADO, "version": VERSION, "ejemplos": lista})
        if ruta.startswith("/ejemplo/") and ruta[len("/ejemplo/"):] in EJEMPLOS:
            return self.enviar(EJEMPLOS[ruta[len("/ejemplo/"):]]["archivo"].read_bytes(), "image/jpeg")
        self.enviar({"error": "no existe"}, codigo=404)

    def do_POST(self):
        if not self.es_local():
            return self.enviar({"error": "no permitido"}, codigo=403)
        if urlparse(self.path).path != "/predecir":
            return self.enviar({"error": "no existe"}, codigo=404)
        if clf is None:
            return self.enviar({"error": ESTADO["error"] or "El modelo todavía se está cargando."}, codigo=503)
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= MAX_MB * 1024 * 1024:
            return self.enviar({"error": f"La foto debe pesar menos de {MAX_MB} MB."}, codigo=413)
        try:
            img = abrir(io.BytesIO(self.rfile.read(n)))
        except Exception:                                 # no es una imagen, está dañada o es HEIC
            return self.enviar({"error": "No pude abrir ese archivo. Usa una foto JPG, PNG o WEBP (las HEIC del iPhone no)."}, codigo=415)
        self.enviar(responder(img))


class Servidor(ThreadingHTTPServer):
    allow_reuse_address = False                           # en Windows evita dos programas en el mismo puerto


def ya_abierta(url):
    """¿La aplicación ya está corriendo en ese puerto?"""
    try:
        return json.load(urlopen(f"{url}/estado", timeout=2)).get("version") == VERSION
    except Exception:
        return False


def main():
    for puerto in range(PUERTO + VERSION, PUERTO + VERSION + 10):             # si el puerto está ocupado, prueba el siguiente
        try:
            servidor = Servidor(("127.0.0.1", puerto), Pagina)
            break
        except OSError:
            url = f"http://127.0.0.1:{puerto}"
            if ya_abierta(url):                           # segundo doble clic: solo vuelve a abrir la página
                print("La aplicación ya estaba abierta en", url)
                webbrowser.open(url)
                return
    else:
        raise SystemExit("No hay un puerto libre para abrir la aplicación.")
    url = f"http://127.0.0.1:{puerto}"
    print(f"Aplicación abierta en {url} (modelo versión {VERSION})\nPara cerrarla: cerrar esta ventana o presionar Ctrl+C.\nCargando el modelo…")
    threading.Thread(target=cargar_modelo, daemon=True).start()
    threading.Timer(0.8, webbrowser.open, args=(url,)).start()
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("Aplicación cerrada.")


if __name__ == "__main__":
    main()
