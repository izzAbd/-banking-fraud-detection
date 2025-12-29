# helper functions (if needed later)
def load_data(file_path, sep=",", encoding="utf-8"):
    import pandas as pd
    try:
        return pd.read_csv(file_path, sep=sep, encoding=encoding)
    except Exception as e:
        raise RuntimeError(f"Data yüklənmədi: {e}")

def preprocess_data(df):
    return df.copy()


def split_data(df, target_column, test_size=0.2, random_state=42):
    from sklearn.model_selection import train_test_split
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )


def evaluate_model(y_true, y_pred):
    from sklearn.metrics import classification_report, confusion_matrix
    return {
        "report": classification_report(y_true, y_pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_true, y_pred)
    }


def create_pipeline(scaler, model):
    from sklearn.pipeline import Pipeline
    return Pipeline([
        ('scaler', scaler),
        ('model', model)
    ])

def tune_threshold(y_prob, threshold=0.5):
    import numpy as np
    y_prob = np.asarray(y_prob).reshape(-1)
    return (y_prob >= threshold).astype(int)


def get_feature_importance(model, feature_names):
    import pandas as pd

    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    elif hasattr(model, "coef_"):
        importance = model.coef_[0]
    else:
        raise ValueError("Model feature importance dəstəkləmir")

    return pd.Series(importance, index=feature_names).sort_values(ascending=False)


def plot_precision_recall_curve(y_true, y_prob):
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    plt.plot(recall, precision)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.show()


def plot_roc_curve(y_true, y_prob):
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label='AUC = %0.2f' % roc_auc)
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc='lower right')
    plt.show()


def save_model(model, file_path):
    import joblib
    joblib.dump(model, file_path)


def load_model(file_path):
    import joblib
    return joblib.load(file_path)
# End of src/utils.py


