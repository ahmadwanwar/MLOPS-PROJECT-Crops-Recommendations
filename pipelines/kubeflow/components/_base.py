import os
# Image built from docker/Dockerfile.ml: contains the `src` package + dependencies.
BASE_IMAGE = os.getenv("KFP_BASE_IMAGE", "crop-ml:latest")
