import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from tensorflow import keras
from tensorflow.keras import layers
from preprocess import load_data, preprocess, COLUMNS

def align_columns(train_df, test_df):
    for col in set(train_df.columns) - set(test_df.columns):
        test_df[col] = 0
    test_df = test_df[train_df.columns]
    return train_df, test_df

def add_features(df):
    df["bytes_ratio"]     = df["src_bytes"] / (df["dst_bytes"] + 1)
    df["bytes_total"]     = df["src_bytes"] + df["dst_bytes"]
    df["error_rate_diff"] = df["serror_rate"] - df["rerror_rate"]
    df["srv_ratio"]       = df["srv_count"] / (df["count"] + 1)
    return df

def train_xgboost(X_train, y_train):
    print("[*] Training XGBoost...")
    model = XGBClassifier(
        n_estimators=300, max_depth=8, learning_rate=0.1,
        eval_metric="logloss", random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model

def train_neural_network(X_train, y_train, input_dim):
    print("[*] Training Neural Network...")
    model = keras.Sequential([
        layers.Dense(256, activation="relu", input_shape=(input_dim,)),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(X_train, y_train, epochs=10, batch_size=512, validation_split=0.1, verbose=1)
    return model

def train_isolation_forest(X_train):
    print("[*] Training Isolation Forest...")
    model = IsolationForest(contamination=0.1, random_state=42, n_jobs=-1)
    model.fit(X_train)
    return model

def evaluate_xgb(model, X_test, y_test):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n--- XGBoost Results ---")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Attack"]))
    return acc

def evaluate_nn(model, X_test, y_test):
    y_pred = (model.predict(X_test) > 0.5).astype(int).flatten()
    acc = accuracy_score(y_test, y_pred)
    print(f"\n--- Neural Network Results ---")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Attack"]))
    return acc

if __name__ == "__main__":
    train_raw, test_raw = load_data("data/KDDTrain+.txt", "data/KDDTest+.txt")
    train_df = preprocess(train_raw)
    test_df  = preprocess(test_raw)
    train_df = add_features(train_df)
    test_df  = add_features(test_df)
    train_df, test_df = align_columns(train_df, test_df)

    X_train = train_df.drop(columns=["label"])
    y_train = train_df["label"]
    X_test  = test_df.drop(columns=["label"])
    y_test  = test_df["label"]

    scaler    = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    print("[*] Applying SMOTE to balance classes...")
    sm = SMOTE(random_state=42)
    X_train_bal, y_train_bal = sm.fit_resample(X_train_s, y_train)
    print(f"[+] After SMOTE: {pd.Series(y_train_bal).value_counts().to_dict()}")

    xgb_model = train_xgboost(X_train_bal, y_train_bal)
    nn_model  = train_neural_network(X_train_bal, y_train_bal, X_train_bal.shape[1])
    iso_model = train_isolation_forest(X_train_s)

    xgb_acc = evaluate_xgb(xgb_model, X_test_s, y_test)
    nn_acc  = evaluate_nn(nn_model,   X_test_s, y_test)

    best_name = "XGBoost" if xgb_acc >= nn_acc else "NeuralNetwork"
    print(f"\n[+] Best model: {best_name} ({max(xgb_acc, nn_acc):.4f})")

    joblib.dump(xgb_model,                "models/xgb_model.pkl")
    joblib.dump(iso_model,                "models/isolation_forest.pkl")
    joblib.dump(scaler,                   "models/scaler.pkl")
    joblib.dump(X_train.columns.tolist(), "models/feature_columns.pkl")
    nn_model.save("models/nn_model.keras")
    joblib.dump(xgb_model,                "models/random_forest.pkl")
    print("[+] All models saved to models/")
