# Clasificación de preguntas insinceras de Quora

Proyecto de redes neuronales para clasificar preguntas de Quora en inglés como sinceras (`0`) o insinceras (`1`) usando el conjunto de datos de la competencia [Quora Insincere Questions Classification](https://www.kaggle.com/competitions/quora-insincere-questions-classification/data).

El dataset original contiene 1,306,122 preguntas con un desbalance marcado: solo el 6.19% pertenece a la clase insincera (`target = 1`). Debido a esto, el accuracy no refleja bien el desempeño (predecir siempre `0` ya da 93.81%), por lo que se usa **F1-score** como métrica principal junto con precision, recall, PR-AUC y ROC-AUC.

## Datos

El dataset no se incluye en el repositorio por tamaño y por las reglas de la competencia. Para obtenerlo:

1. Entra a [Quora Insincere Questions Classification](https://www.kaggle.com/competitions/quora-insincere-questions-classification/data) y acepta las reglas en la pestaña **Rules**.
2. Descarga únicamente `train.csv` (contiene las columnas `qid`, `question_text` y `target`).
3. Súbelo al directorio de trabajo de Colab/Jupyter (también acepta `train.csv.zip`), o usa tu archivo `kaggle.json` en Colab para que el notebook lo descargue de forma automática.

## Modelos comparados

Todos los experimentos se ejecutaron con semilla `42` sobre la misma muestra estratificada de 120,000 preguntas, dividida en 60% entrenamiento (72,000), 20% validación (24,000) y 20% prueba (24,000), conservando el 6.19% de clase positiva en cada partición.

1. **TF-IDF + Regresión Logística (baseline):** unigramas y bigramas (50,000 features) ajustados solo con entrenamiento y `class_weight="balanced"`.
2. **BiGRU desde cero (PyTorch):** capa de embeddings (vocabulario de 30,000 tokens, longitud máxima de 64), GRU bidireccional de 2 capas, mean y max pooling enmascarados y cabeza lineal. Total de 4,367,489 parámetros entrenables.
3. **DistilBERT + LoRA:** `distilbert-base-uncased` congelado con adaptadores LoRA (`r = 8`, `lora_alpha = 16`) en las proyecciones `q_lin` y `v_lin` más la cabeza de clasificación binaria. Se entrenan 738,817 de 67,693,058 parámetros (1.09%).

Ambas redes usan `BCEWithLogitsLoss` y `AdamW`. El threshold de clasificación se optimiza únicamente en validación maximizando F1 y se deja fijo para evaluar una sola vez en prueba.

## Resultados en conjunto de prueba

| Modelo | Cambio principal | F1 | Precision | Recall | PR-AUC | ROC-AUC | Threshold |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + LogReg | Línea base (unigramas y bigramas, pesos balanceados) | 0.5794 | 0.5371 | 0.6290 | 0.5699 | 0.9392 | 0.70 |
| BiGRU (desde cero) | Red recurrente bidireccional con embeddings propios | 0.5572 | 0.5915 | 0.5266 | 0.5529 | 0.9309 | 0.52 |
| **DistilBERT + LoRA** | **Transformer preentrenado con adaptadores LoRA (`r = 8`)** | **0.6540** | **0.6074** | **0.7084** | **0.6748** | **0.9615** | **0.33** |

- La BiGRU sobreajustó a partir de la época 4 al aprender sus embeddings desde cero sobre 72,000 ejemplos (~4,457 positivos), quedando por debajo del baseline en F1 aunque con mayor precision.
- DistilBERT + LoRA superó al baseline por 7.5 puntos de F1 y 10.5 puntos de PR-AUC entrenando 3 épocas.
- El detalle completo de la metodología, curvas de entrenamiento, matriz de confusión, análisis de errores y condiciones de uso se encuentra en [`Reporte_Quora_Redes.pdf`](Reporte_Quora_Redes.pdf).

## Requisitos

- Python 3.10+ o Google Colab (recomendado con GPU T4 para entrenar DistilBERT + LoRA).
- Dependencias listadas en `requirements.txt`.
- Alrededor de 268 MB de espacio en disco para descargar los pesos base de `distilbert-base-uncased` (para inferencia individual en la demostración también puede ejecutarse en CPU).

Nota sobre Google Colab: el entorno de Colab puede traer una versión antigua de `torchao` que entra en conflicto con `peft`. Si aparece un `ImportError` relacionado con `torchao`, basta ejecutar `%pip uninstall -y torchao` antes de cargar el modelo LoRA (ya incluido en la primera celda del notebook).

## Ejecución

### Google Colab (recomendada)

1. Abre `Quora_Insincere_Questions_NN.ipynb` en Google Colab.
2. En **Entorno de ejecución -> Cambiar tipo de entorno de ejecución**, selecciona **GPU T4**.
3. Sube `train.csv` (o `train.csv.zip`) al panel de archivos, o carga tu `kaggle.json` cuando lo pida la celda de datos.
4. Ejecuta las celdas en orden. Para replicar los resultados del reporte conserva `N_SAMPLES = 120_000`. Para entrenar con el 1.3M completo cambia a `N_SAMPLES = None`.

### Local

~~~bash
python -m venv .venv
source .venv/bin/activate  # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Quora_Insincere_Questions_NN.ipynb
~~~

Coloca `train.csv` (o `train.csv.zip`) en la raíz del repositorio antes de ejecutar el notebook para omitir la descarga desde Google Colab. Si usas GPU local, instala la versión de PyTorch correspondiente a tu versión de CUDA desde [pytorch.org](https://pytorch.org/get-started/locally/).

### Demostración

La sección **5. Inferencia sobre ejemplos nuevos** del cuaderno define `predict_question(question)`, que recibe una pregunta en texto plano en inglés y devuelve su probabilidad estimada y su clase con el threshold de validación (`0.33`). Ejemplo de salida obtenida en el notebook:

~~~text
[Sincera (0) | p=0.000] How do neural networks update their weights during backpropagation?
[Insincera (1) | p=0.826] Why are people from that country so stupid and lazy?
~~~

## Estructura del repositorio

~~~text
.
├── Quora_Insincere_Questions_NN.ipynb   # Implementación, entrenamiento, gráficas y demo
├── Reporte_Quora_Redes.pdf              # Reporte técnico y análisis de resultados
├── requirements.txt                     # Dependencias de Python
├── .gitignore                           # Excluye datasets, zips y credenciales
├── LICENSE                              # Licencia MIT
└── README.md                            # Documentación e instrucciones de uso
~~~

## Condiciones de uso y limitaciones

- **Uso recomendado:** apoyo para equipos de moderación humana en plataformas de preguntas en inglés (priorización de revisión), ajustando el threshold según se prefiera reducir falsas alarmas o aumentar la detección.
- **Riesgos en moderación automática:** no se recomienda eliminar contenido ni sancionar usuarios sin supervisión. En prueba hubo 680 falsos positivos frente a 1,052 verdaderos positivos (precision de 0.6074) y se escaparon 433 insinceras (cerca del 29% de la clase positiva).
- **Límites del dominio:** fue entrenado solo con preguntas en inglés, trunca textos por encima de 64 tokens y refleja criterios subjetivos o ruido de etiquetado del dataset original de Quora (como sarcasmo, jerga poco común o spam promocional sin tono agresivo).

## Equipo y participación

| Integrante | Matrícula | Participación |
| --- | --- | --- |
| Santiago Saldaña Subías | A01708446 | Desarrollo del código en Google Colab (preprocesamiento, baseline, BiGRU, DistilBERT + LoRA, gráficas y salidas) y gestión del repositorio. |
| Amaury Manuel Santana Barrios | A01708442 | Redacción y maquetación del reporte técnico en LaTeX, análisis de métricas, curvas de aprendizaje, matriz de confusión y conclusiones. |
| Regina Franco Gutiérrez | A01352605 | Organización de la estructura del repositorio, archivo de dependencias (`requirements.txt`), `.gitignore` y documentación de reproducibilidad. |
