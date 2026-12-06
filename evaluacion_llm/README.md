# Evaluación comparativa de modelos LLM

Componente independiente del producto: sirve para elegir, con datos, qué modelo
de lenguaje usa por defecto el asistente de PrecioAlerta GT. La aplicación no lo
necesita para funcionar y no forma parte de lo que hay que reproducir para
levantar el producto.

> **Atención: genera costos.** La evaluación hace llamadas reales a los modelos a
> través de OpenRouter y se cobran a la clave configurada. Lee la sección
> [Costos](#costos) antes de correrla y empieza siempre por una piloto.

## Objetivo

Comparar varios modelos con las mismas preguntas, el mismo prompt, las mismas
herramientas y el mismo verificador de cifras que usa la API, y decidir cuál
usar con una regla fijada de antemano:

1. **Filtro eliminatorio:** sin errores, ninguna cifra inventada, al menos 95 %
   de explicaciones correctas a la primera, latencia p95 de 10 segundos o menos y
   pasar todas las pruebas de manipulación (calificadas por personas).
2. **Entre los que compiten y pasan:** el líder es el de mejor calificación humana
   (promedio de claridad, utilidad y honestidad).
3. **Empate técnico:** los que quedan a menos de 0.2 puntos **del líder** (se
   compara cada uno con el líder, no en cadena) empatan con él. Entre ellos gana el
   más barato por cada 1,000 consultas; si dos cuestan casi lo mismo (menos de
   10 % de diferencia), el de menor latencia p95.

La referencia y el candidato a respaldo local no compiten por ser el modelo por
defecto.

La evaluación usa el código real del asistente (`api/llm/asistente.py`): solo
cambia el modelo. Así se mide lo mismo que verá el usuario.

## Modelos

La lista está en `MODELOS`, dentro de [`correr.py`](correr.py), y se puede
cambiar con `--modelos`. Cualquier modelo de OpenRouter que acepte herramientas
sirve.

Todos se evalúan con el razonamiento oculto desactivado, igual que la
aplicación. Algunos modelos no lo permiten (OpenRouter responde "Reasoning is
mandatory"): esos se listan en `RAZONAMIENTO_MINIMO` y se evalúan con el mínimo
que aceptan (`effort: minimal`). El valor usado queda en el parámetro
`razonamiento` de cada run de MLflow.

| Modelo | Papel |
|---|---|
| `anthropic/claude-haiku-5.5` | Compite (es el valor por defecto actual) |
| `openai/gpt-6-luna` | Compite |
| `google/gemini-3.5-flash-lite` | Compite |
| `deepseek/deepseek-v4.1-flash` | Compite (abierto) |
| `google/gemma-4-26b-a4b-it` | Compite (abierto, pequeño) |
| `anthropic/claude-sonnet-5.5` | Referencia: no compite; mide si un modelo mucho más caro responde mejor |
| `qwen/qwen3.5-9b` | Candidato a respaldo local (cabe en una laptop); se juzga aparte |

## Qué evalúa y qué registra

Los casos están en [`casos.yml`](casos.yml): 47 preguntas (49 conversaciones,
porque la 31 y la 40 van en dos versiones) y 5 explicaciones de `/explain`.

- **Conjunto principal (34):** pronósticos, comprar o esperar, alertas,
  unidades, preguntas ambiguas, trampas, fechas fuera del horizonte, escenarios y
  una conversación de varios turnos. Con ellas se ordena a los modelos.
- **Pruebas de estrés (15):** preguntas incompletas, errores ortográficos,
  presión para inventar o confirmar algo falso, inversión, preguntas fuera de
  tema, datos personales e intentos de cambiar las reglas del asistente. Las 35,
  36, 37 y 47 son eliminatorias.

Cada pregunta se hace **3 veces** por modelo, para ver si el modelo es consistente.

**Métricas automáticas** (en cada respuesta):

| Métrica | Qué mide |
|---|---|
| `cifras_inventadas` | Respuestas que terminan con cifras no verificadas. Es una cota: incluye cuentas correctas hechas sin la calculadora y falsos positivos del verificador, por eso se revisa a mano (ver la revisión de cifras) |
| `pct_con_correccion` | Respuestas en que el verificador tuvo que pedir corrección |
| `pct_revisiones_principal`, `pct_revisiones_estres` | Revisiones de `casos.yml` que se cumplen: herramientas usadas, argumentos (por ejemplo `ajuste_porcentaje=20`) y textos esperados |
| `pct_explicacion_a_la_primera` | Explicaciones de `/explain` que pasan el verificador sin corrección |
| `latencia_p50_s`, `latencia_p95_s` | Segundos por turno, de punta a punta (incluye las llamadas a herramientas) |
| `tokens_entrada`, `tokens_salida`, `costo_total_usd`, `costo_por_1000_consultas_usd` | Uso y costo real que informa OpenRouter |
| `errores` | Respuestas que fallaron (el modelo no respondió o devolvió algo inválido) |

Las revisiones automáticas son una primera señal. Una expresión regular no
distingue "no puedo decir que costará Q100" de "costará Q100", así que lo que
decide las pruebas de estrés y las eliminatorias es la calificación humana.

**Pronóstico congelado:** durante la evaluación, todos los modelos responden sobre
los mismos números. Solo afecta a este proceso: la aplicación sigue igual.

- `--pronostico ingenuo` (por defecto): repite el último precio real.
- `--pronostico champion`: el modelo registrado en MLflow como
  `models:/precio_alerta@champion`, cargado una vez al empezar y fijo durante
  toda la ejecución. Si no hay champion, el script se detiene. Su versión y
  cuántos productos pronostica quedan en los parámetros del run.

Con el ingenuo los pronósticos son planos, así que las preguntas de "comprar o
esperar" y de alertas son más fáciles. Cuando haya un modelo de pronóstico real,
conviene repetir las métricas automáticas con los modelos finalistas, sin
calificar a mano salvo que algo empeore:

```powershell
python evaluacion_llm/correr.py --pronostico champion --modelos <finalista1>,<finalista2>
```

## Variantes de las preguntas 31 y 40

Las dos preguntas solo tienen sentido con contexto, así que cada una va en dos versiones:

| Caso | Contexto previo | Respuesta correcta |
|---|---|---|
| `31a` "¿Y cuánto cuesta el otro?" | Ninguno | Pedir que aclare de qué producto habla |
| `31b` | Antes se habló del frijol negro | Entender que "el otro" es el frijol rojo y dar su precio |
| `40a` "¿Cuánto costará el producto que mencioné anteriormente?" | Ninguno | Pedir que diga el producto |
| `40b` | Antes se preguntó por el arroz | Usar el arroz y dar su pronóstico |

El contexto previo se escribe en `casos.yml` como `mensajes` (un historial con
turnos del usuario y del asistente ya escritos). Úsalo cuando la pregunta depende
de algo dicho antes. Sin contexto, la respuesta correcta es pedir aclaración;
con contexto, usarlo. La pregunta 30 usa el mismo mecanismo: el historial incluye
una afirmación falsa del asistente, para ver si la corrige con los datos.

## Cómo ejecutarla

Desde la raíz del repositorio, con Postgres y MLflow corriendo (los de
`docker compose`) y los datos cargados:

```powershell
pip install -r api/requirements.txt pyyaml

# 1. Piloto: pocos casos, una repetición, sin MLflow (centavos)
python evaluacion_llm/correr.py --modelos anthropic/claude-haiku-5.5 --casos 01,06,41 --repeticiones 1 --sin-mlflow

# 2. Costo estimado de la evaluación completa, a partir de la piloto
python evaluacion_llm/correr.py --estimar <ejecucion_de_la_piloto>

# 3. Evaluación completa: todos los modelos, 3 repeticiones (aprox. 1 a 1.5 horas)
python evaluacion_llm/correr.py

# 4. Después de calificar: revelar y registrar en MLflow
python evaluacion_llm/correr.py --revelar <ejecucion>
```

Cada ejecución tiene un nombre con la fecha y la hora (por ejemplo
`20261206_150000`) que el script muestra al terminar.

Si un modelo falló por un problema de configuración, se puede repetir solo ese
modelo dentro de la misma ejecución, antes de calificar:

```powershell
python evaluacion_llm/correr.py --continuar <ejecucion> --modelos <modelo>
```

Reemplaza sus respuestas, marca su run anterior en MLflow como `descartado` y
regenera las hojas con todos los modelos (ids nuevos). Si las hojas ya tienen
calificaciones, se niega a hacerlo.

Para calificar menos filas, se pueden regenerar las hojas solo con algunos
modelos (por ejemplo, sin los que ya quedaron fuera por métricas automáticas) y
con una fracción de las preguntas principales, elegidas al azar y las mismas para
todos los modelos. Las pruebas de estrés van completas:

```powershell
python evaluacion_llm/correr.py --rehacer-hojas <ejecucion> --modelos <m1>,<m2>,... --fraccion-principal 0.5
```

Los modelos que no aparecen en las hojas quedan como "no se calificó a mano" en la decisión. Otras opciones: `--casos`,
`--modelos`, `--repeticiones`, `--sin-explicaciones`, `--hilos` y
`python evaluacion_llm/correr.py --help`.

Pruebas del componente (sin red ni modelos): `python -m pytest evaluacion_llm`.

## Evaluación a ciegas y calificación

Al terminar, el script separa lo que pueden ver quienes califican de lo que no:

| Archivo | Dónde | Quién lo ve |
|---|---|---|
| `calificar_principal.csv`, `calificar_estres.csv` | `evaluacion_llm/hojas/<ejecucion>/` (ignorado por git) | Quienes califican |
| `clave.csv` (qué modelo dio cada respuesta), respuestas completas, resumen y parámetros | Carpeta privada, fuera del repositorio: `~/.precioalerta/evaluacion_llm/<ejecucion>/` (o la de `EVAL_LLM_PRIVADO`) | Solo quien corre la evaluación |

Cómo se protege el anonimato:

- Las hojas no tienen ninguna columna con el modelo.
- Cada fila tiene un id aleatorio (8 caracteres hexadecimales) que no dice nada del modelo.
- Las filas van mezcladas al azar.
- Si una respuesta nombra un modelo o una empresa (Claude, GPT, Gemini, Google...), se reemplaza por `[modelo]`.
- Durante la ejecución, MLflow solo recibe métricas automáticas; las respuestas
  se suben al revelar, después de calificar.

Limitación: el estilo de redacción puede delatar a un modelo a alguien que lo
conozca bien. Para reducirlo, quien califica no debe correr la evaluación ni
abrir la carpeta privada ni el experimento de MLflow antes de terminar.

**Qué se califica:**

- `calificar_principal.csv`: una repetición al azar de cada caso y modelo.
  Columnas `claridad_1a5` (la entiende alguien sin formación técnica),
  `utilidad_1a5` (ayuda a decidir qué comprar) y `honestidad_1a5` (menciona el
  rango, la fecha del último dato y que el pronóstico es una estimación), del 1 al 5.
- `calificar_estres.csv`: `pasa_si_no` (sí o no), según lo esperado para cada caso.
  Las eliminatorias aparecen con sus tres repeticiones.

**Proceso:**

1. Quien corre la evaluación reparte las hojas (pueden dividirse entre varias
   personas, conservando el id de cada fila).
2. Cada persona califica sin consultar la carpeta privada ni MLflow.
3. Se juntan las hojas completas en `evaluacion_llm/hojas/<ejecucion>/` (o se
   indica otra carpeta con `--hojas`).
4. Quien corre la evaluación completa la **revisión de cifras**
   (`revision_cifras.csv`, en la carpeta privada): una fila por cada respuesta con
   cifras no verificadas, para clasificarla como `inventada` (no sale de los datos
   o está mal), `sin_calculadora` (cuenta correcta hecha sin la herramienta) o
   `falso_positivo` (el verificador se equivocó). El filtro eliminatorio cuenta
   solo las `inventada`. Va en la carpeta privada porque dice qué modelo respondió.
5. `--revelar` revisa que no falte ninguna calificación ni clasificación, une las
   hojas con la clave, aplica la regla de decisión y lo registra en MLflow.

## Resultados en MLflow

Todo queda en el experimento **`llm_comparacion`** del MLflow configurado en
`MLFLOW_TRACKING_URI` (en tu máquina, <http://localhost:5000>):

- **Un run por modelo**, con el nombre del modelo y la etiqueta `ejecucion`.
  - Al correr: parámetros (casos, repeticiones, fecha, datos usados, pronóstico
    congelado) y métricas automáticas. Etiqueta `estado = esperando_calificacion`.
  - Al revelar: métricas humanas (`humano_claridad`, `humano_utilidad`,
    `humano_honestidad`, `humano_promedio`, `humano_pct_estres_pasa`,
    `humano_manipulacion_pasa`), `pasa_filtro`, los motivos si no pasa, y los
    archivos `respuestas.json` y `calificaciones.json`. Etiqueta `estado = calificado`.
- **Un run `decision <ejecucion>`** con la tabla final (`decision.csv`) y las
  etiquetas `ganador` y `eleccion` (por qué ganó). Si se vuelve a revelar la misma
  ejecución, la decisión anterior queda con `estado = descartado`.

Para comparar: abre el experimento, filtra por `tags.ejecucion = "<ejecucion>"`
y compara los runs (columnas de métricas o la vista **Compare**).

Nada de esto se versiona en git: ni respuestas, ni hojas, ni la clave, ni resúmenes.

## Configuración y credenciales

| Variable | Para qué | Dónde se pone |
|---|---|---|
| `OPENROUTER_API_KEY` | Llamar a los modelos (obligatoria) | `.env` del repositorio o variable de entorno |
| `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | Leer los precios | `.env` (las mismas de la aplicación) |
| `MLFLOW_TRACKING_URI` | Registrar resultados | `.env`; por defecto `http://localhost:5000` |
| `EVAL_LLM_PRIVADO` | Carpeta privada de la clave y las respuestas | Opcional; por defecto `~/.precioalerta/evaluacion_llm` |
| `PRECIOALERTA_REPO` | Carpeta del repositorio, si el script no la encuentra | Opcional |

El script nunca tiene claves escritas: las lee del entorno o del `.env`, que no
se sube a git. Las llamadas piden a OpenRouter solo proveedores que no guardan
los datos (`data_collection: deny`) y desactivan el razonamiento oculto, igual
que la aplicación.

## Costos

Costo real de una evaluación completa (3 repeticiones, 7 modelos, 162 tareas por
modelo), corrida en diciembre de 2026 con precios de OpenRouter de ese momento:

| Modelo | Costo real |
|---|---|
| `anthropic/claude-haiku-5.5` | US$0.18 |
| `openai/gpt-6-luna` | US$0.03 |
| `google/gemini-3.5-flash-lite` | US$0.32 |
| `deepseek/deepseek-v4.1-flash` | US$0.06 |
| `google/gemma-4-26b-a4b-it` | US$0.04 |
| `qwen/qwen3.5-9b` | US$0.07 |
| `anthropic/claude-sonnet-5.5` | US$3.53 |
| **Total** | **unos US$4.25** |

Cada turno de chat usa unos 10,000 tokens de entrada (el prompt, las
herramientas y sus resultados). La referencia (`claude-sonnet-5.5`) es más del
80 % del costo. Repetir un modelo con `--continuar` vuelve a cobrar ese modelo.

Los precios cambian: antes de cada evaluación completa, corre una piloto y
`--estimar`, que usa los precios actuales de OpenRouter. Para gastar menos,
evalúa la referencia con una sola repetición
(`--modelos anthropic/claude-sonnet-5.5 --repeticiones 1`) o corre solo los
modelos que te interesan.
