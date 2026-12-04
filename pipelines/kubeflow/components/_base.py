import os
# Image built from docker/Dockerfile.ml: contains the `src` package + dependencies.
# Non-`:latest` tag avoids Kubernetes defaulting imagePullPolicy=Always on local Minikube.
BASE_IMAGE = os.getenv("KFP_BASE_IMAGE", "crop-ml:v1")
