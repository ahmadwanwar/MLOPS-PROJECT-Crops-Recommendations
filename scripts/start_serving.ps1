
$ErrorActionPreference = "Stop"

Set-Location (Join-Path $PSScriptRoot "..")

function Assert-NativeSuccess {
    param([string]$Message)

    if ($LASTEXITCODE -ne 0) {
        throw $Message
    }
}

Write-Host "Initializing persistent Docker volumes..."

docker volume create crop-feedback
Assert-NativeSuccess "Feedback volume creation failed."

docker volume create crop-mlflow-data
Assert-NativeSuccess "MLflow volume creation failed."

docker run --rm --user root `
    -v crop-feedback:/app/data/feedback `
    crop-api:v2 `
    chown -R appuser:appuser /app/data/feedback

Assert-NativeSuccess "Feedback volume initialization failed."

docker run --rm --user root `
    -v crop-mlflow-data:/app/mlflow_data `
    crop-api:v1 `
    sh -c "mkdir -p /app/mlflow_data/artifacts && chown -R appuser:appuser /app/mlflow_data"

Assert-NativeSuccess "MLflow volume initialization failed."

Write-Host "Validating Docker Compose configuration..."

docker compose -f compose.serving.yml config --quiet
Assert-NativeSuccess "Invalid Compose configuration."

Write-Host "Starting serving stack..."

docker compose -f compose.serving.yml up -d
Assert-NativeSuccess "Compose startup failed."

docker compose -f compose.serving.yml ps

Write-Host "Serving stack started."
