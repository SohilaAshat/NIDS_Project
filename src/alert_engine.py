
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from preprocess import preprocess, COLUMNS

# Known attack signatures categorized by type
ATTACK_SIGNATURES = {
    'DoS':   ['neptune', 'smurf', 'pod', 'teardrop', 'land', 'back'],
    'Probe': ['satan', 'ipsweep', 'nmap', 'portsweep'],
    'R2L':   ['guess_passwd', 'ftp_write', 'imap', 'phf', 'multihop', 'warezmaster', 'warezclient', 'spy'],
    'U2R':   ['buffer_overflow', 'loadmodule', 'perl', 'rootkit'],
}

def get_attack_category(label_name):
    for category, attacks in ATTACK_SIGNATURES.items():
        if label_name in attacks:
            return category
    return 'Unknown'

def generate_alert(row_index, prediction, confidence, raw_label=None):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    if prediction == 1:
        category = get_attack_category(raw_label) if raw_label else 'Unknown'
        return {
            'timestamp':  timestamp,
            'index':      row_index,
            'status':     'ATTACK',
            'category':   category,
            'confidence': f"{confidence:.2%}"
        }
    return {
        'timestamp':  timestamp,
        'index':      row_index,
        'status':     'NORMAL',
        'category':   '-',
        'confidence': f"{confidence:.2%}"
    }

def run_alert_engine(n_samples=20):
    # Load saved models
    rf_model = joblib.load('models/random_forest.pkl')
    scaler   = joblib.load('models/scaler.pkl')

    import sys
    sys.path.insert(0, 'src')
    from preprocess import load_data
    _, test_raw = load_data('data/KDDTrain+.txt', 'data/KDDTest+.txt')

    # Prepare test data
    test_df   = preprocess(test_raw)
    train_raw = pd.read_csv('data/KDDTrain+.txt', header=None, names=COLUMNS)
    train_df  = preprocess(train_raw)

    for col in set(train_df.drop(columns=['label']).columns) - set(test_df.columns):
        test_df[col] = 0

    X_test     = test_df[train_df.drop(columns=['label']).columns]
    raw_labels = test_raw['label'].values

    X_scaled = scaler.transform(X_test)
    probs    = rf_model.predict_proba(X_scaled)
    preds    = rf_model.predict(X_scaled)

    # Generate alerts for first n_samples
    alerts = []
    for i in range(n_samples):
        confidence = max(probs[i])
        alert = generate_alert(i, preds[i], confidence, raw_labels[i])
        alerts.append(alert)

    # Print results
    print(f"\n{'='*60}")
    print(f"  NIDS ALERT ENGINE — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")
    print(f"{'#':<5} {'Status':<10} {'Category':<10} {'Confidence':<12} {'Time'}")
    print(f"{'-'*60}")
    for a in alerts:
        icon = '(!!)' if a['status'] == 'ATTACK' else '(ok)'
        print(f"{a['index']:<5} {icon} {a['status']:<8} {a['category']:<10} {a['confidence']:<12} {a['timestamp']}")

    attacks = [a for a in alerts if a['status'] == 'ATTACK']
    print(f"\n[*] Summary: {len(attacks)}/{n_samples} attacks detected")

    # Save log
    pd.DataFrame(alerts).to_csv('models/alerts_log.csv', index=False)
    print("[+] Log saved to models/alerts_log.csv")

if __name__ == "__main__":
    run_alert_engine(n_samples=20)
