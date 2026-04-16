import sys, traceback
print("Python:", sys.version, flush=True)
try:
    import tensorflow as tf
    print("TF:", tf.__version__, flush=True)
except Exception as e:
    print("TF IMPORT ERROR:", flush=True)
    traceback.print_exc()
    sys.exit(1)
try:
    import annoy
    print("Annoy: OK", flush=True)
except Exception as e:
    print("ANNOY IMPORT ERROR:", flush=True)
    traceback.print_exc()
try:
    import umap
    print("UMAP:", umap.__version__, flush=True)
except Exception as e:
    print("UMAP IMPORT ERROR:", flush=True)
    traceback.print_exc()
print("DONE", flush=True)
