# Versión 2 del modelo: criterios fijados ANTES de entrenar (2026-11-23)

**Objetivo.** Swin-T con 9 clases (las 8 + "Otro") que (a) diga cuándo una foto no es una hoja de mango y (b) dependa menos del fondo.

**Qué cambia respecto de la versión 1.** Los mismos 5 folds, hiperparámetros y semilla. Se agregan:
- clase "Otro": hojas de otras plantas (Flavia, PlantDoc), objetos (Imagenette), texturas (DTD) y fondos vacíos;
- la mitad de las fotos de mango del train se ven con la hoja pegada sobre otro fondo (incluidos los fondos de otras clases de mango). Las hojas de Flavia pasan por el mismo proceso, para que el montaje no delate la clase.

**Separación de fuentes.** Especies, plantas, objetos y texturas se dividen por categoría: las del test no se usan para entrenar ni para elegir la época.

**Se usa la versión 2 en la aplicación solo si se cumplen las dos:**
1. en las 596 fotos del test, como máximo 2 errores (responder "Otro" cuenta como error);
2. rechaza (responde "Otro") al menos el 90 % de las imágenes que no son mango, de categorías no vistas, con el mismo número de imágenes por fuente. Las fuentes del criterio son cuatro: Flavia, PlantDoc, Imagenette y DTD (200 imágenes de cada una, o el mínimo común si alguna tiene menos). Los casos más difíciles (hojas de Flavia montadas sobre fondos de mango, y fondos de mango sin hoja) se informan aparte y no cuentan para el criterio.

**Se informa siempre, mejore o no:** acierto en mango de test con fondos cambiados, rechazo por fuente, comparación con la versión 1 + umbral de confianza 0,9, y las 36 fotos de internet (solo como referencia: ya se habían visto).

**El test ya se usó una vez** para la versión 1. Aquí se usa para comprobar el criterio 1, no para ajustar nada. Se entrena una sola vez la configuración de arriba; si no cumple, se expone la versión 1.

**Nota (2026-11-23, antes del entrenamiento real).** Para probar que el código funcionaba se entrenó un modelo descartable de 1 época, con DTD simulada, y el ensayo imprimió también sus resultados en los conjuntos de test. No se cambió ninguna decisión ni hiperparámetro por verlos.
