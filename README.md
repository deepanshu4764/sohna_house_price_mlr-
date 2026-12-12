# Property Price Regression — Model Training & Interactive Demo

Portfolio repository · Maintained by [Deepanshu](https://github.com/deepanshu4764)

## Problem and solution

Multiple linear regression experiment with a training script, a small included CSV, saved model and Streamlit interface. Training uses a fixed random train/test split but does not report evaluation metrics.

## Technology

Python, Streamlit, NumPy, joblib and scikit-learn-compatible model inference.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

To rebuild the model with the included training data, run `python train_model.py` from the repository root.

## Limitations

This is an educational prototype, not a professional property valuation service. Dataset provenance, model generalization and error metrics need validation. Load serialized models only from trusted sources, and keep library versions compatible with training. Future work: reproducible training, MAE/RMSE reporting, larger representative datasets and input validation.
