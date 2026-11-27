# Trabajo final de Visión Artificial — Mango Leaf Disease (PyTorch)

## Contexto
- Dataset: **Mango Leaf Disease Dataset** (Kaggle `warcoder/mango-leaf-disease-dataset`), ~4.000 imágenes, 8 clases (7 enfermedades + Healthy), aproximadamente balanceadas.
- El usuario está aprendiendo: explicar en **español**, de forma breve, qué se hace en cada paso. El código debe ser claro y comentado (se presenta y se explica).
- Preguntar antes de instalar paquetes pesados o borrar archivos.

## Temas
1. **Preparación del dataset**: partición 70/15/15 estratificada por grupos "misma hoja" sin data leakage, CSV en `splits/`, preprocesamiento, data generator, GANs para aumento (**solo con train**).
   - Grupos = componentes conexas de: sesión de captura (timestamp del nombre, ≤ 10 s, misma clase) ∪ pHash Hamming ≤ 4 (misma clase) ∪ similitud coseno de embeddings ResNet50-ImageNet ≥ 0.95 (misma clase). MD5 duplicados se eliminan. Comparar solo dentro de la clase evita encadenar clases; umbrales de embedding < 0.95 colapsan clases enteras.
   - Reparto voraz por clase (grupos de mayor a menor → partición con mayor déficit); los 5 folds usan el mismo algoritmo.
   - `splits/v1_con_fuga/` y `results/v1_con_fuga/`: primera partición (solo pHash) con fuga de ráfagas de la misma hoja; se conserva como evidencia para el informe.
   - **No re-ejecutar el Tema 1 en otra PC** (laboratorio/Colab): los grupos dependen de un umbral sobre embeddings calculados en GPU y la partición podría cambiar. Copiar la carpeta `splits/` (las rutas son relativas).
   - **GAN** (`src/gan.py` + `notebooks/tema1_gan.ipynb`): GAN condicional tipo BigGAN/SAGAN a 128×128 (BatchNorm condicional, D con proyección, normalización espectral, hinge, TTUR 1e-4/4e-4 con 1 paso de D, DiffAugment, EMA). Se entrena **solo con train** y con `python -m src.gan` (reanudable desde `models/gan_cond128_last.pt`); el mejor generador por FID (contra el train) queda en `models/gan_cond128_best.pt`. Parada: 12 evaluaciones (30 mil iteraciones) sin mejorar el FID, sin tope práctico (max_iters = 1 millón). FID/KID con Inception-v3 de torchvision (no comparable con los papers). Las sintéticas van a `splits/synthetic/` + `splits/train_gan.csv` (rutas relativas a `splits/`, `group = -1`) y se agregan **solo al train** con `make_loaders(synthetic=...)`. Resultado: 167,5 mil iteraciones (23 h), mejor FID 46,0 (it 137,5 mil), sin memorización. Con EfficientNetB0 (3 semillas), reales + 100 % sintéticas: val loss 0,0123 frente a 0,0304 de solo reales. El control previsto (`real_2x`) **no hacía los mismos pasos** (early stopping en 8–14 épocas); el correcto es `real_dup` (`src/gan_control.py`, `results/tema1_gan_control_dup.csv`: 0,0135): **sin efecto detectable propio de las sintéticas**. **Elegido antes del test**: comparar `efficientnet_b0_gan_mas100_s{42,43,44}` con `efficientnet_b0_gan_real_s{...}`.
   - **Sesgo de captura** (`notebooks/tema4_analisis_sesgo_fondo.ipynb`): cada clase se fotografió en 1–3 días; solo con el fondo (borde de la imagen) se acierta ~80–90 % en val. Grad-CAM muestra que la ResNet50 mira sobre todo la hoja. Documentarlo como limitación en el informe.
2. **Hiperparámetros con Hyperband**: Optuna + `HyperbandPruner` (lr, epochs, batch size, modelo, etc.). Se optimiza la **val loss** (no la accuracy, que satura en 100 %), nunca sobre test. `src.train.fit(on_epoch_end=...)` permite `trial.report` / `trial.should_prune()` por época.
3. **Validación cruzada**: K-fold estratificado por grupos (k=5) sobre train+val (`splits/trainval_folds.csv`). En el informe se explican los demás tipos (hold-out, LOOCV, leave-p-out, Monte Carlo, repeated, group, time series). Leave-p-out y Monte Carlo (`GroupShuffleSplit`) se analizan sin entrenar en la sección 6 de `tema3_validacion_cruzada.ipynb` (`results/tema3_lpo_montecarlo.png`); esas celdas se ejecutaron solas: **no re-ejecutar el notebook entero** (re-entrena las DenseNet y pisa los checkpoints `_cv_fold`).
4. **Modelos** (transfer learning vía timm, `src/models.py`): ResNet50, EfficientNetB0, DenseNet121 (CNN); ViT-B/16, Swin-T (Transformers).
5. **Ensambles**: homogéneo, heterogéneo e híbrido (soft voting, voting ponderado, stacking). Los pesos/meta-modelo se ajustan con val u OOF del K-fold, no con test.
   - `src/ensembles.py` + `notebooks/tema5_ensambles.ipynb`, sobre las OOF de 6 configuraciones del Tema 3. Los combinadores se evalúan con K-fold sobre las OOF (mismos folds), y en el stacking la `C` se elige con CV interna.
   - Homogéneo = DenseNet base + HB; heterogéneo = DenseNet HB + ResNet50 + EfficientNetB0; híbrido = [DenseNet homogéneo] + ResNet50 + EfficientNetB0 + ViT + Swin-T (2 niveles).
   - Se guardan `results/tema5_ensambles_config.json` y `models/tema5_stacking_*.joblib`. **Ensamble principal elegido antes del test: Híbrido · Stacking** (se compara con Swin-T solo e Híbrido · Soft voting). En test, cada modelo base = promedio de sus 5 checkpoints `_cv_fold{k}`.
6. **Aprendizaje federado y distribuido**: FedAvg **implementado a mano** en `src/federated.py` (`split_clients` por grupos, IID o no-IID Dirichlet; `local_train`; `fedavg`; `federated_round`). La simulación de Flower necesita Ray (`flwr[simulation]`), que no está instalado y no está garantizado en Windows + Python 3.13: Flower se muestra solo como código de referencia (`ClientApp`/`ServerApp` + `FedAvg`), sin ejecutarlo.
   - `notebooks/tema6_federado.ipynb`: EfficientNetB0, 5 clientes, 10 rondas, E=1. Experimentos: centralizado (= FedAvg con 1 cliente), IID, no-IID α=0.5 y 0.1, y α=0.5 con E=3; además, cada cliente entrenando solo (α=0.1). El historial se reutiliza si `results/tema6_historial.csv` ya tiene el experimento (borrar sus filas para re-entrenarlo). El código de Flower (API de mensajes 1.42: `flwr.clientapp`/`flwr.serverapp`) se define pero no se simula (`RUN_FLOWER=False`).
   - **Distribuido** (`src/distributed.py` + `notebooks/tema6_distribuido.ipynb`): DistributedDataParallel con 2 procesos en CPU, backend gloo (una sola GPU; Windows no tiene NCCL), lanzados con `torch.multiprocessing.spawn`. (1) Equivalencia: 2 procesos × lote 8 = 1 × lote 16 (máx. dif. de pesos 2,4e-7, red en `eval()` y SGD). (2) EfficientNetB0, 640 imágenes de train, 2 épocas: val acc 95,0 % (1 proceso) y 96,2 % (2 procesos), sin aceleración (2,6 frente a 2,4 min). Modelos en `models/efficientnet_b0_ddp_w{1,2}.pt` y resultados en `results/tema6_ddp_*`. Por terminal: `python -m src.distributed equivalencia|entrenar --world 2`.

7. **Evaluación final con test** (`notebooks/evaluacion_final_test.ipynb`, ya ejecutado): único notebook que carga el test. No entrena ni ajusta nada; las probabilidades se guardan en `results/test_probs/<checkpoint>.npy` y el resumen en `results/final_test_resumen.csv`. Las diferencias se juzgan con bootstrap pareado por grupos "misma hoja" (129 grupos, IC 95 %).
   - Resultados: Hyperband > DenseNet base (consistente); el K-fold acierta el orden pero es optimista; Híbrido · Stacking 0 errores y test loss 0,0017, **empata con Swin-T (5 folds)**, supera al soft voting; FedAvg: por test loss el orden es el esperado con E = 1, por errores no es monótono, e IC con 0; GAN mas100 < real en 3/3 semillas, pero **frente a `real_dup` (agregado después de ver el test) el IC contiene 0**; solo borde 92,3 % en test (el test comparte el sesgo). Los IC miden la variación entre hojas, no entre entrenamientos.
   - No volver a "elegir" con estos resultados: cualquier cambio posterior de modelos usaría el test para decidir.
8. **Prueba externa con fotos de internet** (`notebooks/prueba_externa_internet.ipynb`): mide el cambio de dominio. Fotos con licencia libre (Wikimedia Commons, iNaturalist) en `externo/fotos/<Clase>/` + `externo/fuentes.csv` (fuente, licencia, autor, grupo = observación). Se verifica con pHash y embeddings que ninguna sea copia del dataset. Las eligió Claude (IA), sin revisión de un experto; las que incumplen el criterio se marcan en la columna `excluir` (no se borran). Resultado: 12/36 con Swin-T 5 folds (IC por autor 16–63 %). Sin fotos de Die Back ni Powdery Mildew. Para agregar fotos propias: ponerlas en la carpeta de su clase y re-ejecutar.
   - `src/predict.py`: predicción sin DataLoader (`abrir`, `predict_probs`, `predict_folds`, `predict_hibrido`) y demo por terminal `python -m src.predict foto.jpg` (Swin-T, 5 folds).
   - **Aplicación local** (`ProbarModelo.bat` → `src/app.py` + `src/app.html`): servidor de la biblioteca estándar en 127.0.0.1:8765, sin instalar nada; carga los 5 Swin-T una vez, muestra las 8 clases y avisa si la confianza es < 0,9. Ejemplos en `demo/` (1 foto de test por clase, al azar con semilla 42). Fotos de prueba para la clase en `fotos de prueba/` (`python -m src.demo_pruebas`): hojas de la GAN, hojas de `demo/` sobre otro fondo (4 elegidas después de ver una grilla de 80; la tasa de la grilla va en `RESULTADOS.md`) y una foto transformada. El script solo escribe sus subcarpetas `1_gan`, `2_otro_fondo`, `3_transformadas` y conserva la sección 4 de `RESULTADOS.md`; las fotos sueltas de esa carpeta son del usuario. `fotos de prueba/4_internet/`: 10 fotos nuevas de iNaturalist/Commons (distintas de `externo/`, verificadas con pHash y embeddings; créditos en `fuentes.csv`), solo para la demo: casi todas fallan, como en la prueba externa. La app NO muestra estas fotos como ejemplos (se arrastran). Guía de exposición: `GUIA_EXPOSICION.md`.

9. **Versión 2** (`src/v2.py`, `src/segment.py`, `notebooks/v2_evaluacion.ipynb`): Swin-T con 9 clases (las 8 + "Otro") y fondos cambiados, con los folds e hiperparámetros de la versión 1 (`models/swin_t_v2_cv_fold{k}.pt`). Los criterios se escribieron antes de entrenar (`results/v2_preregistro.md`): 0 errores de 596 (máx. 2) y 98,4 % de rechazo (mín. 90 %) → **la app usa la 2** (`results/v2_decision.json`; `APP_VERSION=1` o `ProbarModelo_version1.bat` para la 1).
   - Hoja de test sobre otro fondo: v1 75,3 % → v2 99,5 %. **En las 36 fotos de internet empeora** (12 → 5 aciertos; a 26 hojas reales les dice "Otro"): por eso la app dice "No la reconozco", no "no es mango". No presentarla como apta para el campo.
   - Datos externos en `~/datasets_externos` (fuera de OneDrive, `DATASETS_EXTERNOS`): Flavia, PlantDoc (kagglehub), DTD, Imagenette; categorías separadas por parte. `python -m src.v2 preparar` / `entrenar` (reanudable).
   - Una versión 3 exige fotos reales de mango en el campo, etiquetadas por alguien que sepa; las 36 de internet ya se vieron.

## Convenciones (obligatorias)
- Semilla **42** en todo (`src.utils.set_seed()`); `random_state=42` en sklearn.
- Imágenes **224×224** con **recorte cuadrado central** (`CenterSquare` en `src/transforms.py`): no deforma y elimina la pista del formato de la foto (320×240 / 240×320 / 240×240 dependen de la clase). No usar `Resize((224,224))` (deforma) ni relleno (las franjas delatan el formato).
- Normalización **del preentrenamiento de cada modelo**: `mean, std = get_norm(nombre)` (`src/models.py`) y pasarlas a `get_train_tf/get_eval_tf(mean=..., std=...)`. ImageNet para las CNN y Swin-T; **(0.5, 0.5, 0.5) para ViT-B/16**.
- Data augmentation **solo en train**.
- **Métrica principal: val loss** (selección de checkpoint, early stopping, Hyperband, comparación entre modelos). Accuracy y F1 macro se reportan, pero saturan en 100 %.
- **El conjunto de test solo se usa al final** para la evaluación definitiva: nunca para entrenar, elegir hiperparámetros, early stopping ni pesos de ensambles. `make_loaders(include_test=True)` solo en el notebook de evaluación final.
- Las rutas en los CSV son **relativas** a la carpeta del dataset (`get_data_root()`), para que funcionen en cualquier PC.
- Checkpoints en `models/<modelo>_<experimento>.pt`; métricas, matrices de confusión y gráficas en `results/`.

## Estructura
```
notebooks/   un notebook por tema (tema1_..., tema2_..., ...)
src/         utils.py (semilla, rutas), transforms.py, datasets.py, models.py, train.py, ensembles.py, federated.py, distributed.py, demo_pruebas.py, gan.py, gan_control.py, predict.py, segment.py, v2.py, app.py/app.html
demo/        8 fotos de test para la demo (una por clase)
externo/     fotos de internet para la prueba externa (fotos/<Clase>/, fuentes.csv)
splits/      train.csv, val.csv, test.csv, trainval_folds.csv, class_to_idx.json, distribucion.csv
models/      checkpoints (.pt) — no se versionan
results/     métricas, figuras
```
Los notebooks agregan la raíz del proyecto a `sys.path` e importan desde `src`. En Windows, `Dataset` y funciones usadas por los workers deben estar en `src/` (no en el notebook) para que funcione `num_workers > 0`.

## Entorno
- Hardware local: RTX 3050 Laptop (**4 GB VRAM**), 23 GB RAM, Ryzen 5 5600H. Sirve para depurar y para las CNN (batch 16–32 con AMP). ViT/Swin requieren batch 8–16 o `accum_steps`. Hyperband y K-fold conviene correrlos en la PC del laboratorio (8 GB) o en Colab.
- El venv está **fuera de OneDrive** (para no sincronizar GB): `C:\Users\juan1\venvs\iacastro`. Python 3.13 + PyTorch con CUDA.
- Kernel de Jupyter registrado como `iacastro`.

## Cómo correr
```powershell
# Activar el entorno
& "$env:USERPROFILE\venvs\iacastro\Scripts\Activate.ps1"

# Reinstalar en otra PC (torch primero desde el índice CUDA; en Colab ya viene, saltar esa línea)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt

# Abrir los notebooks
jupyter lab notebooks

# Ejecutar un notebook completo sin abrirlo (ej. Tema 4). Usar SIEMPRE el python del venv:
# `jupyter nbconvert` a secas toma el nbconvert del Python 3.14 global y falla.
& "$env:USERPROFILE\venvs\iacastro\Scripts\python.exe" -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=iacastro notebooks/tema4_modelos.ipynb
```
- **Tema 1** (`notebooks/tema1_preparacion_dataset.ipynb`): descarga el dataset con kagglehub y genera `splits/`. Ya está ejecutado en esta PC; en otras PCs **no** se re-ejecuta: se copia `splits/`.
- **Temas 2 a 6**: notebooks `tema2_...` a `tema6_...` que leen `splits/` y usan `src/`.
- Kaggle: si la descarga pide autenticación, poner el token en `%USERPROFILE%\.kaggle\kaggle.json` (o las variables `KAGGLE_USERNAME`/`KAGGLE_KEY`).
- `MANGO_DATA_ROOT` (opcional): apunta a una copia local del dataset y evita kagglehub.
