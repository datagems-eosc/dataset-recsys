import os

# Routes read these at import time; any value works in tests.
os.environ.setdefault("MATHE_DATASET_ID", "mathe-test-dataset")
