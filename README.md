# Full Connect MLP

This project implements two comparable multilayer perceptron variants on low-level TensorFlow primitives:

- Classic MLP: each dense stage receives only the previous stage output.
- Extended MLP: each dense stage receives the original input and every previous dense-stage output.

The package exposes a Keras-like API around layer declaration, model compilation, fitting, evaluation, prediction, and experiment orchestration.

## Package surface

```python
from full_connect_mlp.layers import Dense, Dropout
from full_connect_mlp.models import ClassicMLP, ExtendedMLP

layers = [
    Dense(64, activation="relu", input_dim=10),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid"),
]

classic = ClassicMLP(layers)
extended = ExtendedMLP(layers)

classic.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy", "precision", "recall", "f1", "auc"],
    learning_rate=1e-3,
)

history = classic.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=40, batch_size=32)
test_metrics = classic.evaluate(X_test, y_test)
predictions = classic.predict(X_test)
```

For notebook-driven benchmarking the package also exposes:

```python
from full_connect_mlp import BenchmarkNotebookSession, available_datasets, default_architecture_presets

session = BenchmarkNotebookSession(output_dir="outputs/notebook_benchmark")
dataset_catalog = available_datasets(include_optional=True)
presets = default_architecture_presets()
result = session.run_selected(
    groups=["tabular_classification", "regression", "image_classification"],
    architecture_presets=presets,
    seeds=[42],
)
summary = session.summary_frame(result)
tables = session.task_tables(result)
```

## Implemented modules

- src/full_connect_mlp/layers: Dense and Dropout declarative layers.
- src/full_connect_mlp/models: ClassicMLP and ExtendedMLP with different connectivity plans.
- src/full_connect_mlp/training: History and custom training loop built on tf.GradientTape.
- src/full_connect_mlp/data: Titanic loader plus generic dataset registry for tabular, regression, and image benchmarks.
- src/full_connect_mlp/experiments: Titanic wrapper plus generic benchmark runner and artifact generation.
- src/full_connect_mlp/notebook_api.py: notebook-facing benchmark interface with selective and full benchmark modes.

## Benchmark coverage

The benchmark framework is organized by task category:

- Numeric or tabular classification: Titanic, Breast Cancer, Wine.
- Regression: Diabetes by default, California Housing as an optional online dataset.
- Image classification: MNIST, Fashion-MNIST, CIFAR-10, all flattened for MLP comparison.

Each benchmark run keeps the declared hidden layers identical for ClassicMLP and ExtendedMLP. The only difference is the connectivity plan.

## Notebook workflow

The main notebook is stored at notebooks/multi_dataset_benchmark.ipynb.

It is designed for two run modes:

- Selective sections: run only one task group or a custom subset of datasets.
- Full benchmark: launch all configured categories and then build summary tables and exports.

The notebook exports:

- In-notebook pandas tables.
- CSV tables under outputs/benchmark_notebook or the chosen output directory.
- A standalone HTML report with summary and task-specific tables.

## Titanic experiment

Run the built-in comparison with the default config:

```powershell
.\.venv\Scripts\python.exe -m full_connect_mlp.experiments.compare_titanic --config configs/titanic.yaml
```

Artifacts are written to outputs/titanic:

- comparison.json with metrics, histories, summaries, and parameter counts.
- training_curves.png with train and validation curves for both models.

The default Titanic config sets verify_ssl to false because this environment uses a self-signed certificate chain for the OpenML download used by tfds.

Run the generic benchmark suite from the CLI:

```powershell
.\.venv\Scripts\python.exe -m full_connect_mlp.experiments.benchmark --config configs/benchmark.yaml
```

Or via the installed console script:

```powershell
benchmark-suite --config configs/benchmark.yaml
```

Benchmark artifacts are written to outputs/benchmark by default:

- benchmark_runs.csv with one row per architecture and seed.
- benchmark_summary.csv with aggregated mean and std rows.
- task_*.csv files with task-group comparison tables.
- benchmark_results.json with raw records and histories.
- benchmark_report.html with report tables.

## Environment

Install dependencies from the project root:

```powershell
.\.venv\Scripts\python.exe -m pip install --timeout 200 --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --timeout 200 --trusted-host pypi.org --trusted-host files.pythonhosted.org -e .
```

For notebooks, this project includes ipykernel in requirements so the virtual environment can be selected directly as the kernel in VS Code.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
$env:RUN_TITANIC_INTEGRATION='1'; .\.venv\Scripts\python.exe -m pytest -m integration
$env:RUN_BENCHMARK_INTEGRATION='1'; .\.venv\Scripts\python.exe -m pytest tests/test_experiment.py -m integration
```

## Environment caveats

- Titanic uses tfds and must keep verify_ssl=false in this environment because OpenML is behind a self-signed certificate chain.
- California Housing is kept as an optional online benchmark because it may require network access on first fetch.
- Image datasets are flattened intentionally so the comparison stays focused on MLP connectivity rather than convolutional inductive bias.

