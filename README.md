# AI Model Insight Studio

An interactive workspace for evaluating trained models, visualizing predictions, and generating explainability artifacts. The application loads a model and a dataset, computes metrics appropriate for the task, plots residuals and prediction fit, derives SHAP-based feature importance, and exports a compact PDF report. MLflow logging stores metrics in a local tracking directory.

## 1. Overview

The studio accepts a `.joblib` or `.pkl` model and a CSV dataset. The evaluation tab infers whether the problem is classification or regression and computes the corresponding metrics. The explain tab calculates SHAP values to highlight which features drive model outputs. The export tab writes a short report into `artifacts/reports/`. MLflow writes run data into `artifacts/runs/`.

## 2. Environment and Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Copy `.env.example` to `.env` to change the title and local output paths if needed.

Start the app:
```bash
streamlit run src/ui/app.py
```

## 3. Directory Structure

```
ai-model-insight-studio/
├── src/
│   ├── config/settings.py         # environment and paths
│   ├── core/evaluator.py          # metrics & task inference
│   ├── core/explainability.py     # SHAP computations
│   ├── core/visualizer.py         # plots
│   ├── utils/pdf_exporter.py      # PDF output
│   ├── utils/data_loader.py       # CSV reader
│   ├── tracking/mlflow_manager.py # MLflow setup & logging
│   └── ui/app.py                  # Streamlit app
├── artifacts/
│   ├── reports/                   # exported PDFs
│   └── runs/                      # MLflow tracking dir
├── .env.example
├── requirements.txt
├── .gitignore
└── README.md
```

## 4. Evaluation Flow

1. Upload a trained model and a CSV.  
2. Select target and features on the Evaluate tab.  
3. The app infers task type and computes metrics.  
4. SHAP values compute for a sample of rows; feature importance is displayed.  
5. A PDF report saves to `artifacts/reports/`.  
6. Metrics also log to MLflow under `artifacts/runs/`.

## 5. Module Details

- `evaluator.py` contains metric functions and task inference. Probabilities threshold to class labels when necessary.  
- `explainability.py` uses TreeExplainer for tree models where possible and falls back to KernelExplainer on a sample.  
- `visualizer.py` draws prediction fit, residuals, and importance bar charts.  
- `mlflow_manager.py` initializes a local tracking URI and logs metrics.  
- `pdf_exporter.py` writes a minimal PDF with title and metric lines.  
- `ui/app.py` stitches the flow together with Streamlit tabs.  

## 6. Running

```bash
streamlit run src/ui/app.py
```

The sidebar accepts the model artifact and the CSV. The tabs present a consistent order: Overview, Evaluate, Explain, Export.

## 7. Notes

The studio focuses on clarity and useful defaults. It does not guess hyperparameters or perform model search. It treats uploaded pipelines as black boxes and provides evaluation, visualization, and explainability around them.
