from flask import Flask, render_template, jsonify, request, redirect, url_for, session
import pandas as pd
import joblib
import sys
import os
from datetime import datetime
from functools import wraps
from werkzeug.security import generate_password_hash, check_password_hash

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocess import load_data, preprocess, COLUMNS
from database import init_db, save_alert, get_alerts, get_stats

app = Flask(__name__)
app.secret_key = "nids_secret_key_2026"
init_db()

USERS = {
    "admin":   generate_password_hash("admin123"),
    "analyst": generate_password_hash("analyst123"),
}

ATTACK_SIGNATURES = {
    "DoS":   ["neptune","smurf","pod","teardrop","land","back"],
    "Probe": ["satan","ipsweep","nmap","portsweep"],
    "R2L":   ["guess_passwd","ftp_write","imap","phf","multihop","warezmaster","warezclient","spy"],
    "U2R":   ["buffer_overflow","loadmodule","perl","rootkit"],
}

def get_category(label):
    for cat, attacks in ATTACK_SIGNATURES.items():
        if label in attacks:
            return cat
    return "Unknown"

def add_features(df):
    df["bytes_ratio"]     = df["src_bytes"] / (df["dst_bytes"] + 1)
    df["bytes_total"]     = df["src_bytes"] + df["dst_bytes"]
    df["error_rate_diff"] = df["serror_rate"] - df["rerror_rate"]
    df["srv_ratio"]       = df["srv_count"] / (df["count"] + 1)
    return df

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated

print("[*] Loading models and data...")
rf_model     = joblib.load("models/random_forest.pkl")
scaler       = joblib.load("models/scaler.pkl")
feature_cols = joblib.load("models/feature_columns.pkl")

_, test_raw  = load_data("data/KDDTrain+.txt", "data/KDDTest+.txt")
test_df      = preprocess(test_raw)
test_df      = add_features(test_df)
for col in feature_cols:
    if col not in test_df.columns:
        test_df[col] = 0
X_all    = test_df[feature_cols]
X_scaled = scaler.transform(X_all)
preds    = rf_model.predict(X_scaled)
probs    = rf_model.predict_proba(X_scaled)
labels   = test_raw["label"].values
print("[+] Ready!")

sim_index = [0]

def build_result(i):
    conf = round(float(max(probs[i])) * 100, 1)
    return {
        "id":         int(i),
        "prediction": "ATTACK" if int(preds[i]) == 1 else "NORMAL",
        "confidence": conf,
        "true_label": str(labels[i]),
        "category":   get_category(str(labels[i])) if int(preds[i]) == 1 else "-"
    }

@app.route("/login", methods=["GET","POST"])
def login():
    error = ""
    if request.method == "POST":
        username = request.form.get("username","")
        password = request.form.get("password","")
        if username in USERS and check_password_hash(USERS[username], password):
            session["user"] = username
            return redirect(url_for("index"))
        error = "Invalid username or password"
    return render_template("login.html", error=error)

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

@app.route("/")
@login_required
def index():
    return render_template("index.html", user=session.get("user"))

@app.route("/api/data")
@login_required
def api_data():
    results = [build_result(i) for i in range(100)]
    attacks = sum(1 for r in results if r["prediction"] == "ATTACK")
    normals = len(results) - attacks
    return jsonify({"results": results, "summary": {"attacks": int(attacks), "normals": int(normals), "total": int(len(results))}})

@app.route("/api/simulate")
@login_required
def simulate():
    i = sim_index[0] % len(labels)
    sim_index[0] += 1
    result = build_result(i)
    save_alert(
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        result["id"], result["prediction"],
        result["true_label"], result["category"], result["confidence"]
    )
    return jsonify(result)

@app.route("/api/stats")
@login_required
def stats():
    total   = min(sim_index[0], len(labels))
    results = [build_result(i) for i in range(total)]
    attacks = sum(1 for r in results if r["prediction"] == "ATTACK")
    return jsonify({"total": total, "attacks": attacks, "normals": total - attacks, "rate": round(attacks/total*100, 1) if total > 0 else 0})

@app.route("/api/db/alerts")
@login_required
def db_alerts():
    rows = get_alerts(200)
    cols = ["id","timestamp","packet_id","prediction","true_label","category","confidence"]
    return jsonify([dict(zip(cols, r)) for r in rows])

@app.route("/api/db/stats")
@login_required
def db_stats():
    return jsonify(get_stats())

@app.route("/api/reset")
@login_required
def reset():
    sim_index[0] = 0
    return jsonify({"status": "reset"})

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
