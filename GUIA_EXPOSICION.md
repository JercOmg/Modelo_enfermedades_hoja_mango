# Guía para exponer y usar el proyecto

Todo corre en la laptop donde se hizo el trabajo (RTX 3050). Los comandos de abajo se probaron ahí.

## 1. El día anterior (10 minutos)

- [ ] Cargar la laptop y llevar el cargador.
- [ ] Abrir la presentación y descargarla como PowerPoint o PDF, por si no hay internet (menú **Share › Export**).
- [ ] Abrir una vez la aplicación (sección 2) y probar una foto: la primera vez tarda más.
- [ ] Tomar 2 o 3 fotos propias de hojas de mango sobre papel blanco, si se consiguen. Guardarlas en JPG o PNG (las HEIC del iPhone no se abren).
- [ ] Cerrar programas que usen la GPU (juegos, entrenamientos).

## 2. Usar el modelo (la demo)

### Opción A (recomendada): la aplicación

1. En la carpeta del proyecto, **doble clic en `ProbarModelo.bat`**. Se abre una ventana negra (no cerrarla) y la página en el navegador.
2. Esperar a que arriba diga **“Modelo listo”** (unos 10 segundos).
3. Probar una foto de cualquiera de estas formas:
   - clic en una **foto de ejemplo** (8 del test, 3 que no son hojas de mango y 3 de internet);
   - **Elegir una foto** de la computadora;
   - **arrastrar** la foto a la página;
   - copiar una imagen y **pegarla** con Ctrl + V.
4. Leer el resultado: la enfermedad y su confianza, **“No la reconozco”** (no se parece a las hojas del dataset) o **“No estoy seguro”** (confianza menor a 90 %).
5. Para cerrarla, cerrar la ventana negra.

No necesita internet y las fotos no salen de la computadora.

**Comparar las dos versiones:** abrir también `ProbarModelo_version1.bat` (se abre en otra pestaña). `ProbarModelo.bat` usa la versión 2.

**Orden sugerido en la exposición:**
1. Una foto del test: las dos versiones aciertan.
2. La primera de *No son hojas de mango* que tiene fondo blanco (una hoja de viburno japonés, *Viburnum awabuki*): la versión 1 dice “sana” con 94 %; la versión 2, “No la reconozco”.
3. *Hoja sana* de internet: la versión 1 dice Gorgojo cortador (42 %) y la versión 2, “No la reconozco”. **Sí es mango: ese es el límite.**
4. Una foto propia, si la hay.

**Fotos de prueba** (carpeta `fotos de prueba\`: se arrastran a la app o se eligen con **Elegir una foto**; qué responde cada versión en `fotos de prueba\RESULTADOS.md`):
- **GAN · …**: hojas que no existen, inventadas por la GAN. Las dos versiones reconocen la clase pedida (la de *hoja sana*, con menos de 90 %).
- **Agallas sobre fondo de cancro**: la mejor para el sesgo de captura. La versión 1 dice *cancro bacteriano* con 97 %, la clase **del fondo**; la versión 2 acierta. Aclarar que se eligió para mostrar un fallo: en 80 combinaciones de hoja y fondo, la versión 1 falló 6.
- **Sana sobre madera** y **Antracnosis sobre papel**: las dos aciertan; el fondo no siempre engaña.
- **32 × 32 píxeles** y **Desenfocada**: la versión 2 responde «No la reconozco»; la versión 1 se equivoca con la de 32 × 32.

Para regenerarlas (tarda menos de un minuto): `python -m src.demo_pruebas`.

**Para una foto propia:** una sola hoja, sobre papel blanco, con buena luz y en el centro. Formatos JPG, PNG o WEBP (las HEIC del iPhone no se abren).

### Opción B (plan B): la terminal

Abrir PowerShell en la carpeta del proyecto:

```powershell
cd C:\Users\juan1\OneDrive\Escritorio\iacastro
```

Predecir las 8 fotos de `demo\` (una por clase, elegida al azar del test):

```powershell
& "$env:USERPROFILE\venvs\iacastro\Scripts\python.exe" -m src.predict "demo\*.jpg"
```

Predecir una foto propia:

```powershell
& "$env:USERPROFILE\venvs\iacastro\Scripts\python.exe" -m src.predict "mi_foto.jpg"
```

### Opción C: la captura

Si nada funciona, mostrar `results\app_captura_v2.png`.

### Abrir los notebooks (para mostrar el código y las tablas)

```powershell
& "$env:USERPROFILE\venvs\iacastro\Scripts\python.exe" -m jupyterlab notebooks
```

Se abre el navegador. Los notebooks **ya están ejecutados**: basta con desplazarse y mostrar las tablas y las gráficas. Para la demo dentro de un notebook, abrir `prueba_externa_internet.ipynb` y usar la celda `predecir_foto(ruta)`.

> No usar `python -m jupyter lab`: en esta PC toma el Jupyter de otra versión de Python y falla.

> No volver a ejecutar los notebooks de entrenamiento durante la exposición: tardan de minutos a horas.

## 3. Guion de la exposición (unos 15 minutos)

Presentación: **«Hojas de mango: qué se hizo, por qué y qué salió»** (23 diapositivas, en claude.ai). Cada tema de la rúbrica tiene **qué hicimos / por qué / resultado**, y al final hay dos diapositivas de resumen. Reemplazar `[Integrantes del equipo]` en la portada.

| Minutos | Diapositivas | Qué decir |
| --- | --- | --- |
| 0–2 | 1–4: portada, tres números, el problema, el mapa | El problema, el resultado en una frase y las dos reglas (loss y test una vez) |
| 2–4 | 5–7: Tema 1 (fuga, preprocesamiento, GAN) | Por qué partir por hoja y recortar cuadrado; la GAN y su control |
| 4–7 | 8–11: Temas 2 a 4 (Hyperband, K-fold, otros tipos, modelos) | Cómo se eligió y se comparó |
| 7–9 | 12–14: Temas 5 y 6 (ensambles, federado, distribuido) | Qué aportaron |
| 9–11 | 15–18: test, sesgo, internet, versión 2 | El resultado, **su límite** y el intento de mejorarlo |
| 11–13 | 19–20: demo y fotos de prueba | La aplicación, en el orden sugerido en la sección 2 |
| 13–15 | 21–23: resumen y cierre | Qué hicimos y por qué; qué salió; preguntas |

Cada diapositiva tiene **notas del orador** con lo que conviene decir. La presentación anterior (21 diapositivas) sigue disponible como respaldo.

## 4. Preguntas probables

**¿Por qué no usan la accuracy?** Casi todos los modelos están en 99–100 % y la accuracy ya no distingue. La loss mide qué tan seguro está el modelo de la respuesta correcta.

**¿Cómo evitaron el data leakage?** Agrupando las fotos de la misma hoja (sesión de 10 s o menos, pHash y similitud de ResNet50) y repartiendo grupos completos. Un grupo nunca está en dos particiones.

**¿Usaron el test para elegir algo?** No para elegir modelos. Las comparaciones principales se fijaron antes de abrirlo. Después de abrirlo se agregó un solo control para la GAN, marcado como agregado después.

**¿Por qué Swin-T y no el ensamble?** El ensamble híbrido no se distingue de Swin-T en test (el intervalo de la diferencia contiene el cero), y usa 6 veces más redes. Swin-T ya era el mejor en la validación cruzada.

**¿Y si le pongo una foto que no es una hoja de mango?** La versión 1 siempre elegía una enfermedad. La versión 2 rechaza el 98 % de las imágenes de prueba que no son mango (787 de 800, de categorías que no vio al entrenar). Falla sobre todo con peces, y con fotos reales de campo también rechaza hojas de mango (26 de 36).

**¿La versión 2 es mejor?** En lo que medimos con criterios fijados antes, sí: mismo 100 % en test, 99,5 % con otro fondo (la versión 1, 75 %) y 98 % de rechazo. En fotos de campo acierta menos (5 de 36 frente a 12), pero se equivoca menos (5 diagnósticos errados frente a 24). Ningún criterio exigía fotos de campo, porque no teníamos: es un error de diseño que reconocemos.

**¿La GAN ayudó?** Frente a entrenar solo con fotos reales, sí (gana en las 3 semillas). Pero esas redes también entrenan el doble de pasos. Con un control de los mismos pasos (reales duplicadas), la diferencia no se distingue de cero. El primer control que hicimos estaba mal y lo corregimos; el nuevo se agregó después de ver el test y no cambió ninguna elección.

**¿Por qué el federado no usa Flower?** Su simulador necesita Ray, que no está instalado ni garantizado en Windows con Python 3.13. FedAvg se implementó a mano, y el código de Flower está definido como referencia.

**¿Qué diferencia hay entre federado y distribuido?** El distribuido busca velocidad repartiendo un mismo dataset entre GPU. El federado busca no juntar los datos. El distribuido promedia gradientes en cada paso; el federado, pesos una vez por ronda.

**¿Probaron el distribuido?** Sí, con DistributedDataParallel y 2 procesos en CPU (backend gloo, porque hay una sola GPU y Windows no tiene NCCL). Con 2 procesos × lote 8 los pesos salen iguales que con 1 proceso × lote 16 (diferencia de 2,4·10⁻⁷). No acelera en esta PC, porque los procesos comparten la CPU: acelera con una GPU por proceso.

**¿Por qué no usaron Leave-p-out o Monte Carlo?** Leave-p-out con p = 2 serían 5,7 millones de entrenamientos. Monte Carlo (10 particiones 80/20) dejó el 10 % de las imágenes sin validar nunca y validó otras hasta 6 veces. El K-fold valida cada imagen exactamente una vez.

**¿Funciona con fotos de cualquier celular?** No de forma confiable. Con 36 fotos de internet acierta 12 (33 %), y en el dataset el fondo por sí solo da 92 % en test. Es la limitación principal.

**¿Esa prueba demuestra que el problema es el fondo?** No. Es coherente con eso, pero en las fotos de internet cambian a la vez el fondo, el encuadre, la cámara y el síntoma. Además son pocas, las eligió un asistente de IA sin un experto, y las 12 de Bacterial Canker son del mismo autor.

**¿Usaron inteligencia artificial para hacer el trabajo?** Responder con la verdad según las reglas del curso: el código, los textos y la elección de las fotos de internet se hicieron con ayuda de Claude (asistente de IA).

## 5. Si algo falla

| Síntoma | Qué hacer |
| --- | --- |
| La página dice “Se perdió la conexión” | Se cerró la ventana negra: doble clic otra vez en `ProbarModelo.bat` y recargar |
| La página dice “No se pudo cargar el modelo” | Falta un `.pt` en `models/`, o la GPU está ocupada: cerrar otros programas y volver a abrir |
| `No module named src` | Ejecutar los comandos desde la carpeta del proyecto |
| `CUDA out of memory` | Cerrar otros programas que usen la GPU y reintentar |
| `cannot identify image file` | La foto no es JPG ni PNG: convertirla |
| `FileNotFoundError` en un `.pt` | Falta un checkpoint en `models/`; no copiar el proyecto sin esa carpeta |
| El navegador no abre Jupyter | Copiar en el navegador el enlace `http://localhost:8888/lab?token=…` que muestra la terminal |
| La computadora se congela | Mostrar la captura guardada y seguir con la presentación |

## 6. Qué hay en cada carpeta

- `notebooks/`: un notebook por tema, ya ejecutados.
- `ProbarModelo.bat`: abre la aplicación (versión 2). `ProbarModelo_version1.bat`: la versión 1.
- `src/`: el código que usan los notebooks (`app.py` y `app.html` son la aplicación; `predict.py`, la demo por terminal).
- `models/`: los modelos entrenados (`.pt`). Pesan varios GB, no se comparten por correo.
- `results/`: tablas y figuras.
- `splits/`: las particiones train/val/test.
- `externo/`: fotos de internet y sus créditos.
- `demo/`: 8 fotos de test para la demo, y 3 que no son mango en `demo/otros/`.
