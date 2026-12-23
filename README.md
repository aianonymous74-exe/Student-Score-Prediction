# Student Score Prediction

## 1. Create the Python environment

Open PowerShell in the `Student Score prediction` folder. If `.venv` already works on this machine, go to step 2.

Check whether Python 3.13 is installed:

```powershell
py -3.13 --version
```

If the command reports that Python 3.13 is not installed, install it with Windows Package Manager:

```powershell
winget install --id Python.Python.3.13 --exact
```

After installation, open a new PowerShell window and confirm with `py -3.13 --version`.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

These setup commands use Python 3.13.

## 2. Start the web app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502 - to run normal frontend

streamlit run app_dashboard.py - to run interactive dashboard
```

Open [the local Streamlit app](http://127.0.0.1:8502). Enter a student's details or upload a CSV using the downloadable template. The app uses the existing model and displays predictions on the 0–20 scale. Open **Model evaluation** for the held-out results. Press **Ctrl+C** to stop the server.

## About this project

This regression exercise estimates the final Portuguese course grade after the second grading period from earlier grades, study time and previous failures. Study time bands 1–4 mean under 2, 2–5, 5–10 and over 10 hours per week. The source is the [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance), from two Portuguese schools.

Of 649 records, 519 are used for training and 130 for testing. Five-fold cross-validation on training data selects the model. The held-out Ridge model achieved **MAE 0.743** and **RMSE 1.156** grade points. Using the second period grade directly gave a lower MAE of 0.677 and a higher RMSE of 1.170. These results describe this split and may vary across populations. [Saved evaluation](artifacts/metrics.json)

## Project files

| File or folder | Purpose |
| --- | --- |
| `app.py` | Manual input, CSV predictions and evaluation |
| `dataset.py` | Downloading, cleaning and validating data |
| `model.py` | Prediction and grade range handling |
| `train.py` | Model selection, training and evaluation |
| [Student_Score_Prediction.ipynb](Student_Score_Prediction.ipynb) | Step-by-step notebook with saved results |
| `data/` | Downloaded and cleaned data |
| `artifacts/` | Fitted model, test predictions and evaluation |
| `.streamlit/config.toml` | Local server address and theme |

## Open the notebook or retrain

Open the notebook in JupyterLab to view the saved results or run the training cells.

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

Alternatively, run the training script. Both routes train and evaluate the model and overwrite the files in `artifacts/`.

```powershell
.\.venv\Scripts\python.exe train.py
```
