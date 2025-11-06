# Clasificación de grado de osteoartritis

## Conjunto de datos
<https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity>

Chen, Pingjun (2018), “Knee Osteoarthritis Severity Grading Dataset”, Mendeley Data, V1, doi: 10.17632/56rmx5bjcr.1

## Estructura y notas generales

- Uso `uv` para dependencias.

- Hay un Makefile para reproducir la descarga, sumarización de datos y entrenamientos

- EDA en eda.ipynb

- También scripts para registrar el dataset en W&B, aunque no lo uso.

- Hay dos grupos de experimentos, uno con lightning+timm y otro con yolo


### Callbacks para lightning

- `gradcam.py`: para mostrar en el paso de validación, en cada epoch, 32 muestras del gradiente en la última (o ante-penúltima) capa convolucional. Las imagenes se registran junto al experimento en W&B

- `wandb_cm_callback.py`: muestra la matriz de confusión en la forma que W&B llama "interactive confusion matrix"

- `metrics_callback.py`: No lo estoy usando, se registran las métricas desde el clasificador

### Data module

`knee_data.py`: tiene el Data Module, soporta distintas formas de _data augmentation_ configurables.
También tiene la opción de hacer oversampling para suavizar el desbalance de clases

### Métricas

`custom_metrics.py`: colección de métricas `torchmetrics` apropiadas para el problema.

### Model module

`classifier.py`: En este módulo Lightning se encapsula un _backbone_ provisto por la librería `timm` (pytorch-image-models) preentrenado.

Soporta
    - Modo standard con loss F.cross_entropy
    - Focal loss
    - Cabezal/función de pérdida CORAL.

Usualmente la salida del backbone se reduce a K logits mediante otra capa (esto lo hace `timm`). Para el caso de CORAL son K-1 logits, a partir del cual luego se derivan las K probabilidades y predicciones, además del valor de la función de perdida.

### Lightning CLI

El entrenamiento de `classifier.py` se hace con un LightningCLI _customizado_, `mycli.py`. Luego del entrenamiento se ejecuta automáticamente la evaluación (no hay sintonía de hiperparámetros ni selección formal de modelos). Train y evaluación corren en diferentes runs de W&B, pero se le prefija `eval-` cuando se evalúa (con el conjunto de test).

## Evaluacion

- Los modelos de tipo YOLO los entreno con la herramienta yolo pero los evalúo con un script propio con las mismas métricas que las que uso para los de lightning

- La evaluación la hago en un _run_ separado al de train. Tienen job_type=evaluation en vez de job_type=train

- Tanto los modelos YOLO como los que usan lightning+timm en classifier.py se evalúan con las mismas métricas
