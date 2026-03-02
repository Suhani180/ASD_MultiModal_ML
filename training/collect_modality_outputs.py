import joblib
import numpy as np
import pandas as pd
import torch

def load_tabular_model(path):
    return joblib.load(path)

def load_dl_model(path):
    return joblib.load(path)

def get_tabular_probs(model, X):
    return model.predict_proba(X)[:, 1]

def get_dl_probs(model, X):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32)).squeeze()
        probs = torch.sigmoid(logits).numpy()
    return probs

def align_lengths(*arrays):
    min_len = min(len(a) for a in arrays)
    return [a[:min_len] for a in arrays]