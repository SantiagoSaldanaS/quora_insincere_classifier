# Detección de preguntas insinceras para moderación en línea

Proyecto de redes neuronales para identificar preguntas potencialmente insinceras en Quora. Se plantea como un componente de **moderación a escala**: el modelo asigna una probabilidad de que un texto sea insincero y puede ayudar a priorizar contenido para revisión humana. No sustituye decisiones humanas ni debe usarse para bloquear automáticamente a una persona.

## Objetivo

Clasificar cada pregunta en una de dos clases:

- `0`: pregunta sincera.
- `1`: pregunta insincera: contenido provocador, despectivo, discriminatorio o formulado de mala fe según las etiquetas del conjunto de datos.

El problema está fuertemente desbalanceado: aproximadamente el 6.2 % de las preguntas pertenecen a la clase positiva. Por ello la métrica principal es **F1-score**, complementada con precisión, recall, PR-AUC y ROC-AUC; la exactitud no se usa como métrica principal.

## Datos

Se utiliza `train.csv` de la competencia [Quora Insincere Questions Classification](https://www.kaggle.com/c/quora-insincere-questions-classification). El archivo contiene:

- `qid`: identificador de la pregunta.
- `question_text`: texto de la pregunta.
- `target`: etiqueta binaria.

Los datos se publican divididos en archivos `train.csv.zip.part-*` para respetar el límite de carga web de GitHub. Antes de ejecutar, reconstruye el ZIP con:

```bash
cat train.csv.zip.part-* > train.csv.zip
```

Después, coloca `train.csv.zip` junto al notebook o en el directorio de trabajo de Jupyter/Colab. Al descomprimirlo debe existir `train.csv`. También puede descargarse desde Kaggle.

## Métodos comparados

El notebook usa la misma división estratificada para los tres enfoques: 60 % entrenamiento, 20 % validación y 20 % prueba.

1. **TF-IDF + regresión logística.** Referencia (baseline) lineal con unigramas y bigramas; permite saber si las redes neuronales realmente aportan una mejora.
2. **BiGRU con mean/max pooling.** Red recurrente bidireccional entrenada desde cero en PyTorch. Convierte palabras en embeddings, lee la pregunta en ambos sentidos y combina los tokens relevantes para clasificarla.
3. **DistilBERT + LoRA.** Transformer preentrenado adaptado con LoRA. Se entrenan adaptadores pequeños y la cabeza de clasificación, en vez de actualizar todos los parámetros del modelo; esto reduce memoria y tiempo de entrenamiento.

El umbral de decisión se selecciona exclusivamente en validación buscando el mayor F1 y se congela antes de evaluar la prueba. Así se evita usar el conjunto de prueba para tomar decisiones de ajuste.

## Resultados registrados

La ejecución guardada en el notebook usa una muestra estratificada de 120,000 preguntas. Los resultados de prueba ya registrados son:

| Modelo | F1 | Precisión | Recall | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + LogReg | 0.5794 | 0.5371 | 0.6290 | 0.5699 | 0.9392 |
| BiGRU desde cero | 0.5572 | 0.5915 | 0.5266 | 0.5529 | 0.9309 |

La sección de DistilBERT + LoRA está implementada, pero sus resultados finales no quedaron almacenados en la copia recibida. Debe ejecutarse de principio a fin para completar esa comparación; no se deben inventar métricas durante la presentación.

## Requisitos

- Python 3.10 o Google Colab.
- Para entrenar DistilBERT + LoRA se recomienda una GPU T4 en Colab.
- Dependencias en `requirements.txt`.

## Ejecución en Google Colab (recomendada)

1. Sube `Quora_Insincere_Questions_NN.ipynb` a Google Colab.
2. En **Entorno de ejecución → Cambiar tipo de entorno de ejecución**, selecciona **GPU T4**.
3. Reconstruye `train.csv.zip` a partir de las partes del repositorio y súbelo al directorio de trabajo de Colab, o deja que el notebook descargue los datos con un token de Kaggle.
4. Ejecuta todas las celdas en orden.
5. Para una prueba rápida conserva `N_SAMPLES = 120_000`; para usar el conjunto completo cambia el valor a `None`.

## Ejecución local

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook Quora_Insincere_Questions_NN.ipynb
```

Antes de ejecutar, coloca `train.csv` o `train.csv.zip` en el directorio de trabajo de Jupyter. La instalación de PyTorch puede requerir el comando específico para tu sistema y GPU; consulta la documentación de PyTorch si `pip install torch` no instala una versión compatible.

## Estructura

```text
.
├── Quora_Insincere_Questions_NN.ipynb      # código, experimentos y gráficas
├── train.csv.zip.part-*                     # partes del dataset de entrenamiento
├── requirements.txt                         # dependencias de Python
├── .gitignore                               # excluye datos, credenciales y salidas
└── README.md                                # documentación y reproducción
```

## Limitaciones y uso responsable

- Las etiquetas reflejan las reglas y posibles sesgos del conjunto de Quora; “insincera” no equivale necesariamente a “troll”.
- El modelo puede equivocarse con sarcasmo, contexto cultural, temas políticos y lenguaje ambiguo.
- Los falsos positivos pueden censurar conversaciones legítimas y los falsos negativos pueden dejar pasar contenido dañino. Por eso se propone como herramienta de apoyo y priorización para moderadores humanos.
- El conjunto está en inglés; no se debe asumir el mismo desempeño en español sin datos y validación específicos.

## Autoría y participación

La portada del notebook identifica a Santiago Saldaña Subías (A01708446). Antes de la entrega, completen esta sección con la contribución verificable de cada integrante del equipo.
