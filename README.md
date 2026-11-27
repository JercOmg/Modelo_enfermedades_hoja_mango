# Enfermedades en hojas de mango con visión artificial

Trabajo final de **Visión Artificial** (PyTorch). Clasifica fotos de hojas de mango en **8 clases**: 7 enfermedades y hoja sana. El trabajo sigue los 6 temas de la rúbrica: preparación del dataset, hiperparámetros, validación cruzada, modelos, ensambles y aprendizaje federado y distribuido.

## El resultado en tres números

| | |
|---|---|
| **100 %** | de aciertos en test con Swin-T (promedio de sus 5 modelos): 0 errores en 596 fotos de hojas nunca vistas |
| **0** | hojas compartidas entre entrenamiento y test: las fotos de la misma hoja se agrupan (464 grupos) y ningún grupo se reparte |
| **33 %** | de aciertos con 36 fotos de internet: el modelo funciona con fotos como las del dataset, **todavía no en el campo** |

## Datos

[Mango Leaf Disease Dataset](https://www.kaggle.com/datasets/warcoder/mango-leaf-disease-dataset) (Kaggle; Ahmed y otros, 2023, *Data in Brief*). Son unas 500 fotos por clase de Anthracnose, Bacterial Canker, Cutting Weevil, Die Back, Gall Midge, Healthy, Powdery Mildew y Sooty Mould. Tras borrar 21 copias exactas quedan 3.979 fotos.

Las imágenes **no están en el repositorio**: se descargan con `kagglehub` la primera vez que se ejecuta el código.

## Qué se hizo y por qué

| Tema | Qué se hizo | Por qué así | Resultado |
|---|---|---|---|
| **1. Preparación** | Partición 70/15/15 por **grupos de la misma hoja** (ráfaga ≤ 10 s, pHash o similitud ResNet50 ≥ 0,95), estratificada. Recorte cuadrado central a 224 px, normalización de cada red, augmentation solo en train y un `Dataset` que lee foto por foto. Particiones en CSV con semilla 42 | Hay ráfagas de la misma hoja: repartirlas infla el test. El formato de la foto depende de la clase, y el recorte cuadrado quita esa pista | Train 2.785 · val 598 · test 596, sin fuga |
| **1. GAN** | GAN condicional tipo BigGAN a 128×128, entrenada **solo con train** (23 h) | Aumentar datos con hojas nuevas sin filtrar información de val o test | FID 46 y no memoriza. Frente a un control con los mismos pasos, **no se detecta un efecto propio** de las sintéticas |
| **2. Hiperparámetros** | Optuna + `HyperbandPruner` sobre la **val loss** (lr, weight decay, batch, épocas, modelo) | Hyperband prueba muchas configuraciones y solo deja seguir a las mejores. La accuracy satura en 100 % y no distingue modelos | DenseNet121: val loss 0,0006 frente a 0,0074, con 45 % menos épocas. Gana en 5 de 5 folds y en test |
| **3. Validación cruzada** | K-fold **estratificado y por grupos** (k = 5) sobre train + val. Leave-p-out y Monte Carlo se analizan sin entrenar | Una sola validación es ruidosa. LOOCV y leave-p-out son inviables (p = 2: 5,7 millones de entrenamientos) | Ordena bien los modelos, pero es optimista frente al test |
| **4. Modelos** | Transfer learning con `timm`: ResNet50, EfficientNetB0 y DenseNet121 (CNN); ViT-B/16 y Swin-T (Transformers) | Con ~2.800 fotos no alcanza para entrenar desde cero | Casi todas pasan el 99 % en test; Swin-T es la mejor en el K-fold |
| **5. Ensambles** | Homogéneo, heterogéneo e híbrido, con soft voting, voting ponderado y stacking, ajustados con las predicciones fuera de fold | Combinar modelos que fallan distinto, sin tocar el test | Híbrido · Stacking: 0 errores, pero **empata con Swin-T sola** |
| **6. Federado** | FedAvg **implementado a mano**: 5 huertos simulados, datos IID y no-IID (Dirichlet) | Entrenar un modelo común sin juntar las fotos | Cada huerto solo: 37–70 % en val. Juntos: 96–98 % en test (centralizado: 98,3 %) |
| **6. Distribuido** | `DistributedDataParallel` con 2 procesos (CPU, backend gloo) | Mostrar que repartir el lote equivale a un lote grande | Mismos pesos que con 1 proceso (diferencia 2,4·10⁻⁷) |

**Reglas de todo el trabajo:** semilla 42; la métrica principal es la **val loss**; el **test se usó una sola vez**, al final (`evaluacion_final_test.ipynb`), con las comparaciones escritas antes. Las diferencias se juzgan con bootstrap pareado por hoja (129 grupos, IC 95 %).

### Limitaciones

- **Sesgo de captura.** Cada clase se fotografió en 1 a 3 días, con fondos propios. Una red que solo ve el borde de la foto acierta 92 % en test.
- **Fotos de internet.** Con 36 fotos de internet el acierto baja a 33 % (IC por autor: 16–63 %). Es coherente con el sesgo, pero no aísla la causa. Las fotos las eligió un asistente de IA, sin revisión de un experto.
- **Versión 2.** Agrega la clase «Otro» y fondos cambiados. Con la hoja de test sobre otro fondo pasa de 75 % a 99,5 % de aciertos, y rechaza el 98 % de lo que no es mango. Pero en fotos de campo dice «No la reconozco» a 26 de 36 hojas reales.
- Para usarlo en el campo hacen falta fotos reales de mango, etiquetadas por alguien que sepa.

## Estructura

```
notebooks/        un notebook por tema, ya ejecutados (tema1_… a tema6_…, evaluación final, prueba externa, versión 2)
src/              código reutilizable: datos, modelos, entrenamiento, ensambles, federado, distribuido, GAN, app
splits/           particiones en CSV (train, val, test, folds), con rutas relativas
results/          métricas, matrices de confusión y figuras
demo/             8 fotos de test (una por clase) y 3 que no son mango, para la app
externo/          fotos de internet de la prueba externa (créditos y licencias en fuentes.csv)
fotos de prueba/  fotos para la exposición (resultados en RESULTADOS.md)
Informe_final.docx, GUIA_EXPOSICION.md
```

## Cómo ejecutarlo

Requiere Python 3.13 y una GPU NVIDIA (se usó una RTX 3050 de 4 GB).

```bash
python -m venv venv
# Windows: venv\Scripts\activate    Linux/Mac: source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
jupyter lab notebooks
```

- **No volver a ejecutar el Tema 1** en otra PC: la partición depende de un umbral sobre embeddings calculados en GPU y podría cambiar. Basta con usar la carpeta `splits/` del repositorio.
- Si Kaggle pide autenticación, poner el token en `~/.kaggle/kaggle.json`. Con la variable `MANGO_DATA_ROOT` se puede usar una copia local del dataset.

### Los modelos entrenados no están incluidos

Los checkpoints (`models/`, unos 5 GB) superan los límites de GitHub. Sin ellos, los notebooks se pueden leer con sus resultados, pero para predecir hay que entrenar de nuevo con los notebooks de los Temas 3 y 4 y con `python -m src.v2 entrenar`.

### Aplicación local

Con los checkpoints en `models/`:

```bash
python -m src.app
```

Abre una página en `http://127.0.0.1:8766` para elegir una foto y ver la enfermedad, la confianza, «No la reconozco» o «No estoy seguro». En Windows también se abre con doble clic en `ProbarModelo.bat`. Para una foto suelta por terminal: `python -m src.predict foto.jpg`.

## Créditos

- Dataset: Mango Leaf Disease Dataset (Kaggle), de Ahmed y otros (2023).
- Fotos de internet: Wikimedia Commons e iNaturalist, con licencias Creative Commons o de dominio público. El autor y la licencia de cada una están en `externo/fuentes.csv` y `fotos de prueba/4_internet/fuentes.csv`.
- El código, los textos y la selección de fotos de internet se hicieron con ayuda de Claude, un asistente de IA.
