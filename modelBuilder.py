# IMPORTS

import pickle as pk
import numpy as np
import pandas as pd
import time
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import clone
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt



print("scikit-learn", sklearn.__version__)

# LOAD DATA

df = pd.read_csv("genz_college_admission_prediction.csv")
df = df.sample(n = 50_000, random_state = 0)
print(df.head())

# CHOOSE FEATURES

NUMERIC_COLS     = ["age", "family_income", "high_school_gpa", "sat_score", "act_score", "attendance_rate", "ap_courses", "extracurricular_count", "leadership_positions", "volunteer_hours", "coding_projects", "social_media_hours", "online_certifications", "essay_score", "recommendation_score", "interview_score"]
CATEGORICAL_COLS = ["gender", "state"]
FEATURE_COLS     = NUMERIC_COLS + CATEGORICAL_COLS
TARGET_COL       = "admission_status"

X = df[FEATURE_COLS]
y = df[TARGET_COL]
print(X.dtypes)

# CHECK FOR MISSING SUMS

print("Missing values:", X.isna().sum())
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate rows (not counting student IDs):", df.drop(columns="student_id").duplicated().sum())

# ENCODING

demo = X.iloc[[0, 4, 5, 8]]
print(demo)

# FILL MISSING VALUES

imputer = SimpleImputer(strategy="median").fit(X[NUMERIC_COLS])
print("medians learned:", dict(zip(NUMERIC_COLS, imputer.statistics_)))

pd.DataFrame(imputer.transform(demo[NUMERIC_COLS]), columns=NUMERIC_COLS, index=demo.index)   # row 10: Age filled in

# MAKE GENDER 0/1

gender_encoder = OneHotEncoder(handle_unknown="ignore").fit(X[["gender"]])
print("categories learned:", gender_encoder.categories_[0].tolist())

demo[["gender"]].join(pd.DataFrame(gender_encoder.transform(demo[["gender"]]).toarray(),
                                columns=gender_encoder.get_feature_names_out(), index=demo.index))

# STATE

state_encoder = OneHotEncoder(handle_unknown="ignore").fit(X[["state"]])
print("categories learned:", state_encoder.categories_[0].tolist())

demo[["state"]].join(pd.DataFrame(state_encoder.transform(demo[["state"]]).toarray(),
                                     columns=state_encoder.get_feature_names_out(), index=demo.index))

# PUT INTO PIPELINE

preprocess = ColumnTransformer(
    transformers=[
        # (name,     step,                               columns)
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),     NUMERIC_COLS),   # step 1
        # ("gender",      OneHotEncoder(handle_unknown="ignore"),     ["gender"]),        # step 2
        ("cat", Pipeline([                                            # step 3, two parts:
            ("impute", SimpleImputer(strategy="most_frequent")),          #   fill a blank port with S
            ("onehot", OneHotEncoder(handle_unknown="ignore")),           #   C/Q/S -> 3 columns
        ]),                                               CATEGORICAL_COLS),
    ],
    verbose_feature_names_out=False,   # names like state_C instead of state__state_C
)


# TRAIN / SPLIT (75% / 25%)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=5, stratify=y)
print("train rows:", len(X_train), " test rows:", len(X_test))

log_model = Pipeline([
    ("preprocess", preprocess),                                     # steps 1-3
    ("logreg", LogisticRegression(max_iter=1000, random_state=0, class_weight="balanced")),  # the log_model
])

# Fit score and time Log Reg

start = time.time()
log_model.fit(X_train, y_train)
log_time = time.time() - start # Logistic Regression time

print("Logistic Regression:")
print(f"Training Time: {log_time:.2f}s")
print("Training Accuracy:", round(log_model.score(X_train, y_train), 3))
print("Test Accuracy:", round(log_model.score(X_test, y_test), 3))

# FIT AND SCORE

# log_model.fit(X_train, y_train)
# print("test accuracy:", log_model.score(X_test, y_test))

print("baseline (always predict admitted):", y_test.mean())

# Decision Tree

tree_model = Pipeline([
    ("preprocess", clone(preprocess)), # same encoding as logistic
    ("tree", DecisionTreeClassifier(max_depth=8, random_state=0, class_weight="balanced"))
    ])

# Fit score and time Decision Tree

start = time.time()
tree_model.fit(X_train, y_train)
tree_time = time.time() - start # Decision Tree time

print("Decision Tree:")
print(f"Training Time: {tree_time:.2f}s")
print("Training Accuracy:", round(tree_model.score(X_train, y_train), 3))
print("Test Accuracy:", round(tree_model.score(X_test, y_test), 3))

for depth in [3, 5, 8, 12, None]: # picks the best tree depth
    t = Pipeline([
    ("preprocess", clone(preprocess)), # same encoding as logistic
    ("tree", DecisionTreeClassifier(max_depth=depth, random_state=0, class_weight="balanced"))
    ])
    t.fit(X_train, y_train)
    print(f"max_depth={str(depth):4}  train={t.score(X_train, y_train):.3f}  test={t.score(X_test, y_test):.3f}")

importance = pd.Series(tree_model.named_steps["tree"].feature_importances_,
                       index=tree_model.named_steps["preprocess"].get_feature_names_out()).sort_values(ascending=False)

print(importance.head(10))

# K Nearest Neighbors

kNN_model = Pipeline([
    ("preprocess", clone(preprocess)), # same encoding as logistic
    ("kNN", KNeighborsClassifier(n_neighbors=15, n_jobs=-1))
    ])

# Fit score and time kNN

start = time.time()
kNN_model.fit(X_train, y_train)
kNN_time = time.time() - start # kNN time

start = time.time()
knn_test_acc = kNN_model.score(X_test, y_test)
knn_prediction_time = time.time() - start # kNN time

print("kNN:")
print(f"Training Time: {kNN_time:.2f}s")
print(f"Prediction Time: {knn_prediction_time:.2f}s")
print("Training Accuracy:", round(kNN_model.score(X_train, y_train), 3))
print("Test Accuracy:", round(knn_test_acc, 3))

for k in [3, 5, 11, 15, 25, 51]: # picks the best number of neighbors
    k_model = Pipeline([
    ("preprocess", clone(preprocess)), # same encoding as logistic
    ("knn", KNeighborsClassifier(n_neighbors=k, n_jobs=-1))
    ])
    k_model.fit(X_train, y_train)
    print(f"k={k:3}  train={k_model.score(X_train, y_train):.3f}  test={k_model.score(X_test, y_test):.3f}")

# Random Forest
RF_model = Pipeline([
    ("preprocess", clone(preprocess)), # same encoding as logistic
    ("Random Forest", RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5, class_weight="balanced"
                                             , random_state=0, n_jobs=-1))
    ])

# Fit score and time Random Forest

start = time.time()
RF_model.fit(X_train, y_train)
RF_time = time.time() - start # Random Forest time

print("Random Forest:")
print(f"Training Time: {RF_time:.2f}s")
print("Training Accuracy:", round(RF_model.score(X_train, y_train), 3))
print("Test Accuracy:", round(RF_model.score(X_test, y_test), 3))

for depth in [3, 5, 8, 12, None]: # picks the best tree depth
    t = Pipeline([
    ("preprocess", clone(preprocess)), # same encoding as logistic
    ("Random Forest", RandomForestClassifier(n_estimators=200, max_depth=depth, min_samples_leaf=5, class_weight="balanced"
                                             , random_state=0, n_jobs=-1))
    ])
    t.fit(X_train, y_train)
    print(f"max_depth={str(depth):4}  train={t.score(X_train, y_train):.3f}  test={t.score(X_test, y_test):.3f}")

# Gradient Boosting

GB_model = Pipeline([
    ("preprocess", clone(preprocess)), # same encoding as logistic
    ("Gradient Boosting", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, 
                                                         class_weight="balanced", random_state=0))
    ])

# Fit score and time Gradient Boosting

start = time.time()
GB_model.fit(X_train, y_train)
GB_time = time.time() - start # Gradient Boostin time

print("Gradient Boosting:")
print(f"Training Time: {GB_time:.2f}s")
print("Training Accuracy:", round(GB_model.score(X_train, y_train), 3))
print("Test Accuracy:", round(GB_model.score(X_test, y_test), 3))


# Comparision Table
for name, model, t in [("Logistic Regression", log_model, log_time),
                       ("Decision Tree", tree_model, tree_time),
                       ("kNN", kNN_model, kNN_time),
                       ("Random Forest", RF_model, RF_time),
                       ("Gradient Boosting", GB_model, GB_time),
                       ]:
    print(f"{name} (Training Time {t:.2f}s)")
    print(classification_report(y_test, model.predict(X_test), target_names=["Rejected", "Admitted"]))


# Cross Validation

print("Logistic Regression:   ", cross_val_score(clone(log_model), X_train, y_train, cv=5, scoring="f1_macro").mean().round(3))
print("Decision Tree:", cross_val_score(clone(tree_model),   X_train, y_train, cv=5, scoring="f1_macro").mean().round(3))
print("kNN:   ", cross_val_score(clone(kNN_model), X_train, y_train, cv=5, scoring="f1_macro").mean().round(3))
print("Random Forest:   ", cross_val_score(clone(RF_model), X_train, y_train, cv=5, scoring="f1_macro").mean().round(3))
print("Gradient Boosting:   ", cross_val_score(clone(GB_model), X_train, y_train, cv=5, scoring="f1_macro").mean().round(3))


# Confusion Matrix

ConfusionMatrixDisplay.from_estimator(log_model, X_test, y_test, display_labels=["Rejected", "Admitted"],
                                       cmap="Blues", colorbar=False)
plt.title("Logistic Regression test set")
plt.show()

# Feature Importance
logreg = log_model.named_steps["logreg"]
feature_names = log_model.named_steps["preprocess"].get_feature_names_out()

coef = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': np.round(logreg.coef_[0], 3),
    'Odds Ratio': np.round(np.exp(logreg.coef_[0]), 3),
}).sort_values('Coefficient')
print(f"Intercept: {logreg.intercept_[0]:.3f}")
print(coef)
# Error Analysis
pred  = log_model.predict(X_test)
proba = log_model.predict_proba(X_test)[:, 1]

results = X_test.copy()
results["actual"] = y_test
results["predicted"] = pred
results["Probability admitted"] = proba.round(3)

wrong = results[results["actual"] != results["predicted"]]
print(f"{len(wrong)} wrong out of {len(results)}")

wrong_examples = pd.concat([wrong[wrong["actual"] == 0].head(3),
                            wrong[wrong["actual"] == 1].head(2)])
print(wrong_examples[["high_school_gpa", "sat_score", "interview_score", "essay_score",
          "recommendation_score", "actual", "predicted", "Probability admitted"]])

# CHECK ENCODING IN FITTED MODEL

fitted = log_model.named_steps["preprocess"]
onehot = fitted.named_transformers_["cat"].named_steps["onehot"]
print("Gender categories:", onehot.categories_[0].tolist())
print("State categories:", onehot.categories_[1].tolist())
print("Columns the model sees:", fitted.get_feature_names_out().tolist())



sample = pd.DataFrame(
    [[18, 85000, 3.9, 1450, 32, 96.0, 6, 5, 2, 120, 3, 2.0, 2, 88.0, 90.0, 85.0, "Female", "New York"],   # strong
     [17, 40000, 2.3,  850, 17, 82.0, 0, 1, 0,  10, 0, 7.5, 0, 45.0, 50.0, 40.0, "Male",   "Texas"]],     # weak
    columns=FEATURE_COLS)

encoded = pd.DataFrame(fitted.transform(sample), columns=fitted.get_feature_names_out())
print(encoded)


expected_proba = log_model.predict_proba(sample)
print(pd.DataFrame({"P(rejected)": expected_proba[:, 0], "P(admitted)": expected_proba[:, 1],
              "prediction": log_model.predict(sample)}))

# PICKLE (SERIALIZE) THE MODEL

pk.dump(log_model, open("model.pkl", "wb"))
pk.dump(log_model.named_steps["preprocess"], open("encoder.pkl", "wb"))
print("saved model.pkl")

# UNPICKLE THE MODEL TO CHECK

reloaded = pk.load(open("model.pkl", "rb"))
print("same probabilities after reload:", np.allclose(reloaded.predict_proba(sample), expected_proba))
