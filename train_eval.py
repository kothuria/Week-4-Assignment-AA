"""
train_eval.py
Pipeline builder, GridSearchCV wrapper, and evaluation helpers.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, RocCurveDisplay)

from features import image_to_hog

def images_to_hog_matrix(images, resize_shape=(64,64)):
    feats = [image_to_hog(im, resize_shape=resize_shape) for im in images]
    return np.vstack(feats)

def build_pipeline():
    # Wrap feature extraction into FunctionTransformer so it's part of the Pipeline
    def extractor(X):
        return images_to_hog_matrix(X)
    return Pipeline([
        ('hog', FunctionTransformer(func=extractor, validate=False)),
        ('scaler', StandardScaler()),
        ('svc', SVC(probability=True))
    ])

def run_grid_search(X_train, y_train, cv_splits=5, n_jobs=1):
    pipe = build_pipeline()
    param_grid = [
        {'svc__kernel': ['linear'], 'svc__C': [0.1, 1.0, 10.0]},
        {'svc__kernel': ['rbf'], 'svc__C': [0.1, 1.0, 10.0], 'svc__gamma': ['scale', 'auto']},
    ]
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    gs = GridSearchCV(pipe, param_grid, cv=cv, scoring='f1', n_jobs=n_jobs, verbose=2)
    gs.fit(X_train, y_train)
    return gs

def evaluate_and_save(model, X_test, y_test, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:,1]
    else:
        y_proba = None

    # Metrics
    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred)),
        'recall': float(recall_score(y_test, y_pred)),
        'f1': float(f1_score(y_test, y_pred))
    }
    if y_proba is not None:
        try:
            metrics['roc_auc'] = float(roc_auc_score(y_test, y_proba))
        except Exception:
            metrics['roc_auc'] = None
    else:
        metrics['roc_auc'] = None

    # Save metrics to a CSV
    import csv
    metrics_path = os.path.join(out_dir, 'metrics.csv')
    with open(metrics_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['metric', 'value'])
        for k, v in metrics.items():
            writer.writerow([k, v])

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5,5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax)
    fig.suptitle('Confusion Matrix')
    cm_path = os.path.join(out_dir, 'confusion_matrix.png')
    fig.savefig(cm_path)
    plt.close(fig)

    # ROC curve
    roc_path = None
    if y_proba is not None:
        fig2, ax2 = plt.subplots()
        RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax2)
        ax2.set_title('ROC Curve')
        roc_path = os.path.join(out_dir, 'roc_curve.png')
        fig2.savefig(roc_path)
        plt.close(fig2)

    # Return saved paths and metrics
    return {'metrics': metrics, 'metrics_csv': metrics_path, 'confusion_matrix': cm_path, 'roc_curve': roc_path}
