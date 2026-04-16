# Guía de Configuración del Entorno

## Requisitos previos

- **Conda** (Miniconda o Anaconda) instalado
- **Windows 10/11** (probado). Linux/Mac debería funcionar sin el fix de DLL.

---

## Paso 1: Crear el entorno conda

```bash
conda create -n nbo python=3.12 -y
conda activate nbo
```

## Paso 2: Instalar dependencias

```bash
pip install tensorflow==2.21.0 annoy==1.17.3 scikit-learn pandas numpy matplotlib seaborn joblib umap-learn
```

O una por una si hay problemas:

```bash
pip install tensorflow==2.21.0
pip install annoy==1.17.3
pip install scikit-learn
pip install pandas numpy
pip install matplotlib seaborn
pip install joblib
pip install umap-learn
```

## Paso 3: Verificar la instalación

```bash
conda activate nbo
python -c "import tensorflow as tf; print(f'TensorFlow {tf.__version__}')"
python -c "from annoy import AnnoyIndex; print('Annoy OK')"
python -c "import sklearn; print(f'scikit-learn {sklearn.__version__}')"
python -c "from umap import UMAP; print('UMAP OK')"
```

Deberías ver algo como:

```
TensorFlow 2.21.0
Annoy OK
scikit-learn 1.x.x
UMAP OK
```

---

## Fix para Windows (TensorFlow DLL)

TensorFlow 2.21+ en Windows puede fallar con un error de DLL al importar. Esto ya está resuelto en la primera celda de cada notebook, pero si corrés scripts desde terminal, agregá esto **antes** de importar TensorFlow:

```python
import os, sys
nbo_bin = os.path.join(sys.prefix, 'Library', 'bin')
os.environ['PATH'] = nbo_bin + os.pathsep + os.environ.get('PATH', '')
import tensorflow as tf
```

---

## Ejecución de los notebooks

Activá el entorno y abrí Jupyter o VS Code:

```bash
conda activate nbo
cd "Recommendation Neuronal Network Two Towers Project"
```

Ejecutar los notebooks **en orden**:

| Orden | Notebook | Qué hace | Qué genera |
|:-----:|----------|----------|------------|
| 1 | `01_data_exploration.ipynb` | EDA + generación de datos sintéticos | `data/raw/*.csv` |
| 2 | `02_feature_engineering.ipynb` | Transformación de features | `data/processed/*.npy` + transformers `.joblib` |
| 3 | `03_model_training.ipynb` | Entrenamiento del Two Tower | `data/models/best_model.keras` + embeddings + index |
| 4 | `04_inference_demo.ipynb` | Inferencia y visualización | Recomendaciones, UMAP, heatmap |

> **Importante**: Cada notebook depende de los outputs del anterior. No se pueden ejecutar fuera de orden.
