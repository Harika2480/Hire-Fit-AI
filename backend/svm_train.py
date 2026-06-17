import pandas as pd
import pickle
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline

# SVM ante enti?
# Support Vector Machine — data points madhya best boundary draw chestundi
# "Ee resume Software Engineer side unda, ML Engineer side unda?" ani decide chestundi
# Linear kernel — straight line boundary
# C=5.0 — boundary strictness (high C = strict boundary)
# class_weight=balanced — imbalanced data handle cheyyadaniki

DATASET_PATH = "Resume.csv"
df = pd.read_csv(DATASET_PATH)

text_col = None
for col in df.columns:
    if "resume" in col.lower() or "str" in col.lower():
        text_col = col
        break

CATEGORY_MAP = {
    "INFORMATION-TECHNOLOGY": "Software Engineer",
    "ENGINEERING":            "Software Engineer",
    "CONSTRUCTION":           "Software Engineer",
    "AUTOMOBILE":             "Software Engineer",
    "AVIATION":               "Software Engineer",
    "BANKING":                "Data Analyst",
    "FINANCE":                "Data Analyst",
    "ACCOUNTANT":             "Data Analyst",
    "BUSINESS-DEVELOPMENT":   "Data Analyst",
    "HEALTHCARE":             "Data Analyst",
    "HR":                     "Data Analyst",
    "AGRICULTURE":            "Data Analyst",
    "DESIGNER":               "Frontend Developer",
    "DIGITAL-MEDIA":          "Frontend Developer",
    "ARTS":                   "Frontend Developer",
    "APPAREL":                "Frontend Developer",
    "BPO":                    "Backend Developer",
    "CONSULTANT":             "Backend Developer",
    "FITNESS":                "Machine Learning Engineer",
    "SALES":                  "DevOps Engineer",
    "PUBLIC-RELATIONS":       "DevOps Engineer",
}

df["hirefit_role"] = df["Category"].map(CATEGORY_MAP)
df = df.dropna(subset=["hirefit_role"])

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s\+\#]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df["clean_resume"] = df[text_col].apply(clean_text)

le = LabelEncoder()
y = le.fit_transform(df["hirefit_role"])

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_resume"], y, test_size=0.2, random_state=42, stratify=y
)

# SVM Pipeline
svm_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 3),
        stop_words="english",
        sublinear_tf=True,
        min_df=1
    )),
    ("svm", SVC(
        kernel="linear",      # straight line boundary
        C=5.0,                # boundary strictness
        probability=True,     # probability output kavali
        random_state=42,
        class_weight="balanced"  # imbalanced data fix
    ))
])

print("Training SVM...")
svm_pipeline.fit(X_train, y_train)

y_pred = svm_pipeline.predict(X_test)
print(f"SVM Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(classification_report(y_test, y_pred, target_names=le.classes_))

with open("svm_model.pkl", "wb") as f:
    pickle.dump(svm_pipeline, f)
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("svm_model.pkl saved!")