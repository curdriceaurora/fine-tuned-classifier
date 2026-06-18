param(
    [string]$DataPath = "data/category_train.json",

    [string]$OutputDir = "logistic_regression/outputs",

    [string]$PackageOutputDir = "logistic_regression/package-dist/house-question-classifier",

    [string]$PackageModuleName = "house_question_classifier",

    [string]$PackageDistributionName = "house-question-classifier",

    [int]$Seed = 3407,

    [int]$MaxIter = 2000,

    [string]$EmbeddingModel = "sentence-transformers/all-MiniLM-L6-v2",

    [switch]$BuildImage
)

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Split-Path -Parent $scriptDir
$resolvedDataPath = Join-Path $repoRoot $DataPath
$resolvedOutputDir = Join-Path $repoRoot $OutputDir
$resolvedPackageOutputDir = Join-Path $repoRoot $PackageOutputDir
$categoryModulePath = Join-Path $repoRoot "fine-tuning/domain/categories.py"

function Invoke-DockerComposeOrThrow {
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments,

        [Parameter(Mandatory = $true)]
        [string]$FailureMessage
    )

    & docker compose @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw $FailureMessage
    }
}

function New-ReusablePackage {
    param(
        [Parameter(Mandatory = $true)]
        [string]$PackageRoot,

        [Parameter(Mandatory = $true)]
        [string]$ModuleName,

        [Parameter(Mandatory = $true)]
        [string]$DistributionName,

        [Parameter(Mandatory = $true)]
        [string]$TrainingOutputDir,

        [Parameter(Mandatory = $true)]
        [string]$CategoriesSourcePath
    )

    $srcRoot = Join-Path $PackageRoot "src"
    $moduleRoot = Join-Path $srcRoot $ModuleName
    $artifactsRoot = Join-Path $moduleRoot "artifacts"

    $classifierPath = Join-Path $TrainingOutputDir "classifier.joblib"
    $metadataPath = Join-Path $TrainingOutputDir "classifier_metadata.json"

    if (-not (Test-Path -LiteralPath $classifierPath)) {
        throw "Unable to create reusable package because classifier artifact was not found at $classifierPath"
    }
    if (-not (Test-Path -LiteralPath $metadataPath)) {
        throw "Unable to create reusable package because classifier metadata was not found at $metadataPath"
    }
    if (-not (Test-Path -LiteralPath $CategoriesSourcePath)) {
        throw "Unable to create reusable package because category source file was not found at $CategoriesSourcePath"
    }

    New-Item -ItemType Directory -Force -Path $artifactsRoot | Out-Null

    Copy-Item -LiteralPath $classifierPath -Destination (Join-Path $artifactsRoot "classifier.joblib") -Force
    Copy-Item -LiteralPath $metadataPath -Destination (Join-Path $artifactsRoot "classifier_metadata.json") -Force
    Copy-Item -LiteralPath $CategoriesSourcePath -Destination (Join-Path $moduleRoot "categories.py") -Force

    $initContent = @"
from .predictor import ClassificationResult, QuestionClassifier

__all__ = ["ClassificationResult", "QuestionClassifier"]
"@
    Set-Content -LiteralPath (Join-Path $moduleRoot "__init__.py") -Value $initContent -Encoding UTF8

    $predictorContent = @"
from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

import joblib
from sentence_transformers import SentenceTransformer

from .categories import CATEGORY_OUTPUT_CODES


ARTIFACTS_PACKAGE = "artifacts"


@dataclass(frozen=True)
class ClassificationResult:
    question: str
    category: str
    code: str
    confidence: float


class QuestionClassifier:
    def __init__(
        self,
        classifier: Any,
        embedder: SentenceTransformer,
    ) -> None:
        self._classifier = classifier
        self._embedder = embedder

    @classmethod
    def load(cls) -> "QuestionClassifier":
        package_root = files(__package__)
        artifacts_root = package_root.joinpath(ARTIFACTS_PACKAGE)
        classifier_path = Path(str(artifacts_root.joinpath("classifier.joblib")))
        metadata_path = Path(str(artifacts_root.joinpath("classifier_metadata.json")))

        stored_payload = joblib.load(classifier_path)
        classifier = stored_payload["classifier"]
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        embedding_model = str(metadata["embedding_model"])
        embedder = SentenceTransformer(embedding_model)
        return cls(classifier=classifier, embedder=embedder)

    def classify(self, question: str) -> ClassificationResult:
        embeddings = self._embedder.encode(
            [question],
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=False,
            normalize_embeddings=True,
        )
        prediction = self._classifier.predict(embeddings)[0]
        probabilities = self._classifier.predict_proba(embeddings)[0]
        max_index = max(range(len(probabilities)), key=lambda index: probabilities[index])
        category = str(prediction)
        code = CATEGORY_OUTPUT_CODES[category]
        return ClassificationResult(
            question=question,
            category=category,
            code=code,
            confidence=round(float(probabilities[max_index]), 4),
        )
"@
    Set-Content -LiteralPath (Join-Path $moduleRoot "predictor.py") -Value $predictorContent -Encoding UTF8

    $pyprojectContent = @"
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "$DistributionName"
version = "0.1.0"
description = "Reusable in-process logistic regression question classifier package."
readme = "README.md"
requires-python = ">=3.10"
dependencies = [
  "joblib",
  "scikit-learn",
  "sentence-transformers",
]

[tool.setuptools]
package-dir = {"" = "src"}
include-package-data = true

[tool.setuptools.packages.find]
where = ["src"]

[tool.setuptools.package-data]
"$ModuleName" = ["artifacts/*.joblib", "artifacts/*.json"]
"@
    Set-Content -LiteralPath (Join-Path $PackageRoot "pyproject.toml") -Value $pyprojectContent -Encoding UTF8

    $readmeContent = @(
        "# $DistributionName",
        "",
        "This package was generated from the trained logistic_regression classifier artifacts in this repository.",
        "",
        "## Install from another project",
        "",
        '```powershell',
        "pip install -e $PackageRoot",
        '```',
        "",
        "## Usage",
        "",
        '```python',
        "from $ModuleName import QuestionClassifier",
        "",
        "classifier = QuestionClassifier.load()",
        'result = classifier.classify("Who serviced the pump for the front water feature?")',
        "",
        "print(result.category)",
        "print(result.code)",
        "print(result.confidence)",
        '```',
        ""
    ) -join [Environment]::NewLine
    Set-Content -LiteralPath (Join-Path $PackageRoot "README.md") -Value $readmeContent -Encoding UTF8
}

Write-Host "Running logistic regression training"
Write-Host "Data path: $resolvedDataPath"
Write-Host "Output dir: $resolvedOutputDir"
Write-Host "Reusable package dir: $resolvedPackageOutputDir"
Write-Host "Embedding model: $EmbeddingModel"

New-Item -ItemType Directory -Force -Path $resolvedOutputDir | Out-Null
New-Item -ItemType Directory -Force -Path $resolvedPackageOutputDir | Out-Null

Push-Location $repoRoot
try {
    if ($BuildImage) {
        Write-Host "Building logistic regression training image"
        Invoke-DockerComposeOrThrow -Arguments @("-f", "docker-compose.yml", "build", "logistic_regression") -FailureMessage "Unable to build the logistic regression training image."
    }
    else {
        Write-Host "Skipping logistic regression image build"
    }

    Write-Host "Running logistic regression training in Docker"
    $trainCommand = @(
        "python",
        "-m", "logistic_regression.train"
    )
    Invoke-DockerComposeOrThrow -Arguments (@("-f", "docker-compose.yml", "run", "--rm", "logistic_regression") + $trainCommand) -FailureMessage "Logistic regression training failed."

    Write-Host "Creating reusable package"
    New-ReusablePackage `
        -PackageRoot $resolvedPackageOutputDir `
        -ModuleName $PackageModuleName `
        -DistributionName $PackageDistributionName `
        -TrainingOutputDir $resolvedOutputDir `
        -CategoriesSourcePath $categoryModulePath

    Write-Host "Reusable package created at: $resolvedPackageOutputDir"
    Write-Host "Install it from another project with:"
    Write-Host "  pip install -e `"$resolvedPackageOutputDir`""
}
finally {
    Pop-Location
}
