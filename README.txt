# Desarrollo de un modelo de Deep Learning para la clasificación de suelos mediante el uso de Transfer Learning y arquitecturas residuales

## Descripción

Este proyecto implementa un modelo de **Deep Learning** para la clasificación automática de imágenes de diferentes tipos de suelo utilizando **Transfer Learning** sobre la arquitectura **ResNet-50**.

El modelo fue desarrollado en **Google Colab** utilizando **PyTorch** y entrenado con un conjunto de imágenes pertenecientes a siete categorías de suelo. Durante el proceso se aplicaron técnicas de preprocesamiento y aumento de datos para mejorar la capacidad de generalización del modelo.

El objetivo es demostrar la aplicación de redes neuronales convolucionales (CNN) en tareas de clasificación de imágenes orientadas al ámbito agrícola.

---

## Características

- Clasificación automática de imágenes de suelo.
- Implementación mediante Transfer Learning.
- Arquitectura ResNet-50 preentrenada.
- Entrenamiento y evaluación utilizando PyTorch.
- Preprocesamiento y Data Augmentation.
- Evaluación mediante Accuracy, Precision, Recall y F1-Score.
- Matriz de confusión para el análisis del rendimiento.

---

## Dataset

El conjunto de datos utilizado corresponde al siguiente dataset de Kaggle:

**Soil Types Image Classification Dataset**

🔗 **Enlace al dataset:**

> https://www.kaggle.com/xxxxxxxxxxxxxxxx

**Categorías:**

- Alluvial Soil
- Arid Soil
- Black Soil
- Laterite Soil
- Mountain Soil
- Red Soil
- Yellow Soil

> Debido al tamaño del dataset, las imágenes no se incluyen en este repositorio.

---

## Tecnologías utilizadas

- Python
- Google Colab
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- PIL (Python Imaging Library)

---

## Arquitectura del modelo

Modelo base:

- ResNet-50 (Preentrenado con ImageNet)

Transfer Learning:

- Congelación inicial de capas.
- Ajuste fino (Fine-Tuning) de las últimas capas.
- Capa de clasificación adaptada a 7 clases.

---

## Flujo del proyecto

1. Carga del dataset.
2. Preprocesamiento de imágenes.
3. Data Augmentation.
4. División entrenamiento / validación / prueba.
5. Entrenamiento del modelo.
6. Evaluación.
7. Predicción.
8. Visualización de resultados.

---

## Resultados

El modelo fue evaluado utilizando diferentes métricas de clasificación:

- Accuracy
- Precision
- Recall
- F1-Score
- Matriz de confusión

*(Puedes agregar aquí capturas de pantalla de las gráficas generadas durante el entrenamiento.)*

Ejemplo:

```
Accuracy: XX.XX%

Precision: XX.XX%

Recall: XX.XX%

F1 Score: XX.XX%
```

---

## Estructura del proyecto

```
.
├── CODIGOS/
│   ├── Soil_Classification.ipynb
│   └── ...
├── DATASET.txt
├── Guía de Configuración.pdf
├── README.md
└── .gitignore
```

---

## Instalación

1. Clonar el repositorio

```bash
git clone https://github.com/TU_USUARIO/NOMBRE_DEL_REPOSITORIO.git
```

2. Abrir el notebook en Google Colab.

3. Descargar el dataset desde Kaggle.

4. Configurar las rutas del dataset.

5. Ejecutar las celdas en orden.

---

## Requisitos

- Python 3.10+
- Google Colab
- GPU (recomendado)

Instalar dependencias:

```bash
pip install torch torchvision scikit-learn pandas matplotlib pillow
```

---

## Autor

**Eduardo Tejada**

Ingeniero Informático

---

## Licencia

Este proyecto fue desarrollado con fines académicos y de investigación.