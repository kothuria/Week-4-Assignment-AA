"""
main.py
Fetches Olivetti faces, filters classes 0 & 1, runs GridSearchCV, evaluates and saves artifacts,
and generates a PPTX with embedded results images.
Run: python src/main.py
"""
import os
from pathlib import Path
import joblib
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split

from train_eval import run_grid_search, evaluate_and_save

def build_presentation(ppt_path, out_dir, metrics):
    from pptx import Presentation
    from pptx.util import Inches
    prs = Presentation()

    # Title
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = "SVM Image Classification: Olivetti Faces (Classes 0 vs 1)"
    slide.placeholders[1].text = "HOG features, SVM (linear & RBF), GridSearchCV\nStudent: <your name>"

    # Slide: Dataset
    sl = prs.slides.add_slide(prs.slide_layouts[1])
    sl.shapes.title.text = "Dataset & Experimental Setup"
    tf = sl.shapes.placeholders[1].text_frame
    tf.text = "• Olivetti faces (via scikit-learn). Using classes 0 & 1 only"
    p = tf.add_paragraph(); p.text = "• Binary task with balanced samples per class"
    p = tf.add_paragraph(); p.text = "• Train/test: stratified 80/20, random_state=42"
    p = tf.add_paragraph(); p.text = "• HOG feature extraction + StandardScaler inside Pipeline"
    p = tf.add_paragraph(); p.text = "• GridSearchCV with StratifiedKFold for robust tuning"

    # Slide: Features
    sl = prs.slides.add_slide(prs.slide_layouts[1])
    sl.shapes.title.text = "Feature Extraction: HOG"
    tf = sl.shapes.placeholders[1].text_frame
    tf.text = "• HOG captures local gradient patterns (edges & texture)"
    p = tf.add_paragraph(); p.text = "• Parameters: orientations=9, pixels_per_cell=(8,8)"
    p = tf.add_paragraph(); p.text = "• cells_per_block=(2,2), block_norm='L2-Hys'"
    p = tf.add_paragraph(); p.text = "• Images standardized to 64×64"
    p = tf.add_paragraph(); p.text = "• Feature extraction implemented via FunctionTransformer in Pipeline"

    # Slide: Models/tuning
    sl = prs.slides.add_slide(prs.slide_layouts[1])
    sl.shapes.title.text = "Models & Hyperparameter Tuning"
    tf = sl.shapes.placeholders[1].text_frame
    tf.text = "• SVC (linear & RBF) with probability=True"
    p = tf.add_paragraph(); p.text = "• Grid: C ∈ {0.1, 1, 10}; gamma ∈ {'scale','auto'} for RBF"
    p = tf.add_paragraph(); p.text = "• CV: StratifiedKFold(n_splits=5)"
    p = tf.add_paragraph(); p.text = "• Tuning metric: F1 (balance precision & recall)"
    p = tf.add_paragraph(); p.text = "• Save best estimator for inference and analysis"

    # Slide: Results (text)
    sl = prs.slides.add_slide(prs.slide_layouts[1])
    sl.shapes.title.text = "Evaluation: Test Metrics (0 vs 1)"
    tf = sl.shapes.placeholders[1].text_frame
    tf.text = f"• Accuracy: {metrics['accuracy']:.4f}"
    p = tf.add_paragraph(); p.text = f"• Precision: {metrics['precision']:.4f}"
    p = tf.add_paragraph(); p.text = f"• Recall: {metrics['recall']:.4f}"
    p = tf.add_paragraph(); p.text = f"• F1-score: {metrics['f1']:.4f}"
    p = tf.add_paragraph(); p.text = f"• ROC AUC: {metrics['roc_auc'] if metrics['roc_auc'] is not None else 'N/A'}"

    # Slide: Confusion matrix (image)
    cm_path = os.path.join(out_dir, 'confusion_matrix.png')
    if os.path.exists(cm_path):
        sl = prs.slides.add_slide(prs.slide_layouts[5])  # blank
        sl.shapes.title.text = "Confusion Matrix (Test set)"
        sl.shapes.add_picture(cm_path, Inches(1), Inches(1.2), width=Inches(6))

    # Slide: ROC curve (image)
    roc_path = os.path.join(out_dir, 'roc_curve.png')
    if os.path.exists(roc_path):
        sl = prs.slides.add_slide(prs.slide_layouts[5])  # blank
        sl.shapes.title.text = "ROC Curve (Test set)"
        sl.shapes.add_picture(roc_path, Inches(1), Inches(1.2), width=Inches(6))

    # Slide: Limitations and next steps
    sl = prs.slides.add_slide(prs.slide_layouts[1])
    sl.shapes.title.text = "Limitations & Next Steps"
    tf = sl.shapes.placeholders[1].text_frame
    tf.text = "• Small sample and domain gap (faces ≠ medical images)"
    p = tf.add_paragraph(); p.text = "• Consider transfer learning on domain images"
    p = tf.add_paragraph(); p.text = "• Add calibration for probability outputs"
    p = tf.add_paragraph(); p.text = "• Clinician-in-the-loop validation required"
    p = tf.add_paragraph(); p.text = "• Document data licenses & avoid sensitive attributes"

    prs.save(ppt_path)

def main():
    outdir = Path.cwd() / "outputs_svm_0v1"
    outdir.mkdir(exist_ok=True)
    # Fetch dataset: Olivetti faces
    data = fetch_olivetti_faces()
    X = data.images
    y = data.target
    # Filter for classes 0 and 1
    mask = (y == 0) | (y == 1)
    X = X[mask]
    y = y[mask]
    # split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    # grid search
    gs = run_grid_search(X_train, y_train, cv_splits=5, n_jobs=1)
    best = gs.best_estimator_
    # save model
    model_path = outdir / "svm_olivetti_0v1_model.joblib"
    joblib.dump(best, model_path)
    # evaluate and save figures
    result = evaluate_and_save(best, X_test, y_test, str(outdir))
    # build PPT
    ppt_path = outdir / "SVM_Olivetti_0_vs_1_Presentation.pptx"
    build_presentation(str(ppt_path), str(outdir), result['metrics'])
    print("Done. Outputs saved in:", outdir)

if __name__ == "__main__":
    from pathlib import Path
    from sklearn.datasets import fetch_olivetti_faces
    from sklearn.model_selection import train_test_split
    main()
