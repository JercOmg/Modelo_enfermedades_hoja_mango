# Fotos de prueba para la exposición

Generadas con `python -m src.demo_pruebas` (semilla 42). Ninguna la vieron los modelos al entrenar.
Se prueban arrastrándolas a la app. Resultado de cada versión (✅ acierta, ❌ falla,
❔ «No la reconozco»; *dudosa* = confianza menor a 90 %, la app dice «No estoy seguro»):

## 1. Hojas inventadas por la GAN

La GAN se entrenó solo con el train. Que el clasificador reconozca la clase pedida indica que la GAN aprendió rasgos de cada enfermedad (o de su fondo: el sesgo de captura también está en el train).

| Foto | Qué es | Versión 1 | Versión 2 |
|---|---|---|---|
| `gan_Anthracnose.jpg` | Hoja inventada por la GAN (se le pidió «antracnosis»). No existe. | ✅ antracnosis 100% | ✅ antracnosis 100% |
| `gan_Bacterial Canker.jpg` | Hoja inventada por la GAN (se le pidió «cancro bacteriano»). No existe. | ✅ cancro bacteriano 100% | ✅ cancro bacteriano 100% |
| `gan_Cutting Weevil.jpg` | Hoja inventada por la GAN (se le pidió «gorgojo cortador»). No existe. | ✅ gorgojo cortador 100% | ✅ gorgojo cortador 99% |
| `gan_Die Back.jpg` | Hoja inventada por la GAN (se le pidió «muerte regresiva»). No existe. | ✅ muerte regresiva 100% | ✅ muerte regresiva 100% |
| `gan_Gall Midge.jpg` | Hoja inventada por la GAN (se le pidió «mosquito de las agallas»). No existe. | ✅ mosquito de las agallas 100% | ✅ mosquito de las agallas 99% |
| `gan_Healthy.jpg` | Hoja inventada por la GAN (se le pidió «hoja sana»). No existe. | ✅ hoja sana 76% (dudosa) | ✅ hoja sana 78% (dudosa) |
| `gan_Powdery Mildew.jpg` | Hoja inventada por la GAN (se le pidió «oídio»). No existe. | ✅ oídio 100% | ✅ oídio 80% (dudosa) |
| `gan_Sooty Mould.jpg` | Hoja inventada por la GAN (se le pidió «fumagina»). No existe. | ✅ fumagina 100% | ✅ fumagina 98% |

## 2. Hojas del test sobre otro fondo

Se eligieron después de ver los resultados, para mostrar un fallo y un acierto. En la grilla completa (80 combinaciones: 8 hojas × 10 fondos), la versión 1 acierta 74 (en 13 con menos de 90 % de confianza) y la versión 2 acierta 80 (en 0 con menos de 90 %). De los 6 errores de la versión 1, 3 dicen la clase del fondo. Es una prueba chica (una hoja por clase, fondos del mismo dataset o hechos a mano): la medida completa (596 hojas de test, versión 1: 75,3 %; versión 2: 99,5 %) está en `notebooks/v2_evaluacion.ipynb`.

| Foto | Qué es | Versión 1 | Versión 2 |
|---|---|---|---|
| `Gall_Midge_sobre_Bacterial_Canker.jpg` | Hoja con mosquito de las agallas (test) pegada sobre el fondo de una foto de cancro bacteriano. | ❌ cancro bacteriano 97% | ✅ mosquito de las agallas 100% |
| `Bacterial_Canker_sobre_Anthracnose.jpg` | Hoja con cancro bacteriano (test) pegada sobre el fondo de una foto de antracnosis. | ❌ antracnosis 58% (dudosa) | ✅ cancro bacteriano 100% |
| `Healthy_sobre_madera.jpg` | Hoja sana (test) pegada sobre una mesa de madera. | ✅ hoja sana 100% | ✅ hoja sana 100% |
| `Anthracnose_sobre_papel.jpg` | Hoja con antracnosis (test) pegada sobre papel blanco. | ✅ antracnosis 100% | ✅ antracnosis 100% |

## 3. Una foto del test, transformada

El augmentation del entrenamiento solo incluía volteos, giros de hasta 20°, recortes y cambios leves de color: ninguna de estas fotos sale de él tal cual.

| Foto | Qué es | Versión 1 | Versión 2 |
|---|---|---|---|
| `Anthracnose_girada_90.jpg` | La foto de antracnosis del test, girada 90°. | ✅ antracnosis 100% | ✅ antracnosis 100% |
| `Anthracnose_oscura.jpg` | La foto de antracnosis del test, con poca luz. | ✅ antracnosis 99% | ✅ antracnosis 100% |
| `Anthracnose_borrosa.jpg` | La foto de antracnosis del test, desenfocada. | ✅ antracnosis 99% | ❔ no la reconozco 79% (dudosa) |
| `Anthracnose_blanco_y_negro.jpg` | La foto de antracnosis del test, en blanco y negro. | ✅ antracnosis 97% | ✅ antracnosis 82% (dudosa) |
| `Anthracnose_baja_resolucion.jpg` | La foto de antracnosis del test, a 32 × 32 píxeles. | ❌ muerte regresiva 39% (dudosa) | ❔ no la reconozco 100% |
| `Anthracnose_zoom.jpg` | La foto de antracnosis del test, con zoom a la mitad. | ✅ antracnosis 100% | ✅ antracnosis 100% |

## 4. Fotos de internet (nuevas)

Fotos con licencia libre de **iNaturalist** y **Wikimedia Commons**, distintas de las 36 de la prueba externa (`externo/`). Créditos, licencias y enlaces en `4_internet/fuentes.csv`. Ninguna es copia del dataset ni de `externo/` (distancia pHash mínima 16, similitud coseno máxima 0,85; copia sería ≤ 4 o ≥ 0,95).
Las eligió Claude (IA) mirando miniaturas, sin revisión de un experto. La etiqueta sale del organismo identificado en iNaturalist o del título en Commons; en las sanas se **supone** porque no se ven síntomas. No se encontraron fotos libres y confiables de hojas con antracnosis, oídio, muerte regresiva, gorgojo cortador ni cancro bacteriano (en iNaturalist esos hongos y bacterias aparecen sobre robles, cítricos, etc.).

| Foto | Qué es | Versión 1 | Versión 2 |
|---|---|---|---|
| `agallas_1.jpg` | Hoja con agallas de Procontarinia mangiferae | ❌ antracnosis 47% (dudosa) | ❔ no la reconozco 99% |
| `agallas_2.jpg` | Hojas con agallas de Procontarinia mangiferae | ❌ antracnosis 43% (dudosa) | ❔ no la reconozco 99% |
| `agallas_3.jpg` | Hoja con agallas de Procontarinia mangiferae | ✅ mosquito de las agallas 63% (dudosa) | ❔ no la reconozco 72% (dudosa) |
| `agallas_4.jpg` | Hoja con agallas de Procontarinia mangiferae | ❌ fumagina 40% (dudosa) | ❔ no la reconozco 82% (dudosa) |
| `fumagina_1.jpg` | Hoja con fumagina (Capnodium mangiferae, «on mango») | ❌ mosquito de las agallas 52% (dudosa) | ❔ no la reconozco 69% (dudosa) |
| `sana_1.jpg` | Hoja de una plántula de mango, sobre fondo claro | ✅ hoja sana 55% (dudosa) | ❌ antracnosis 93% |
| `sana_2.jpg` | Plantas jóvenes de mango en el suelo | ❌ gorgojo cortador 56% (dudosa) | ❔ no la reconozco 91% |
| `sana_3.jpg` | Brote con hojas nuevas (cobrizas) de mango | ❌ antracnosis 69% (dudosa) | ❌ antracnosis 58% (dudosa) |
| `hoja_seca.jpg` | Hoja seca de mango en la mano (sin etiqueta de enfermedad) | — antracnosis 50% (dudosa) | — muerte regresiva 95% |
| `fruto_cancro.jpg` | FRUTO (no hoja) con mancha negra bacteriana | ❌ fumagina 38% (dudosa) | ❔ no la reconozco 99% |

**Las fotos que ya estaban en la carpeta** (sin etiqueta conocida):

| Foto | Versión 1 | Versión 2 |
|---|---|---|
| `bacterial-black-spot-of-mango-mango-1552661351.jpg` | antracnosis 55% | no la reconozco 82% |
| `images.jpg` | mosquito de las agallas 81% | mosquito de las agallas 66% |
