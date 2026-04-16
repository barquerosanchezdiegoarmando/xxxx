import sys
print("Python:", sys.version)
print("Importing tensorflow...", flush=True)
import tensorflow as tf
print("TF:", tf.__version__, flush=True)
print("Importing annoy...", flush=True)
import annoy
print("Annoy: OK", flush=True)
print("Importing umap...", flush=True)
import umap
print("UMAP:", umap.__version__, flush=True)
print("ALL IMPORTS OK!", flush=True)
