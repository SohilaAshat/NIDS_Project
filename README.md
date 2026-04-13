# NIDS — AI-Based Network Intrusion Detection System

An AI-powered Network Intrusion Detection System that uses Machine Learning to classify network traffic as normal or malicious.

## Features

- Machine Learning detection (XGBoost + Neural Network)
- SMOTE for class balancing
- Signature-based attack categorization (DoS, Probe, R2L, U2R)
- Interactive dashboard with live simulation
- Real-time alert engine with SQLite logging
- Filter, search, and export alerts to CSV
- Login authentication
- Docker support

## Project Structure 
NIDS_Project/
├── data/               # NSL-KDD dataset
├── models/             # Trained models
├── src/
│   ├── preprocess.py   # Data preprocessing
│   ├── train.py        # Model training
│   ├── alert_engine.py # Alert generation
│   └── database.py     # SQLite database
├── dashboard/
│   ├── app.py          # Flask application
│   └── templates/      # HTML templates
├── Dockerfile
└── requirements.txt
## Dataset

Uses the NSL-KDD dataset — an improved version of the KDD Cup 99 dataset.

- Training: 125,973 samples
- Testing: 22,544 samples
- Features: 41 network traffic features + 4 engineered features

## Models

| Model | Accuracy |
|-------|----------|
| XGBoost | 79.8% |
| Neural Network | 78.9% |

> Note: Lower accuracy on test set is expected — NSL-KDD test set contains novel attack types not seen during training. This reflects realistic deployment conditions.

## Attack Categories

| Category | Attack Types |
|----------|-------------|
| DoS | neptune, smurf, pod, teardrop, land, back |
| Probe | satan, ipsweep, nmap, portsweep |
| R2L | guess_passwd, ftp_write, imap, warezmaster |
| U2R | buffer_overflow, loadmodule, perl, rootkit |

## Installation

### Option 1: Local

```bash
git clone https://github.com/YOUR_USERNAME/NIDS_Project.git
cd NIDS_Project
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install xgboost tensorflow imbalanced-learn
```

Download the dataset:
```bash
cd data
wget https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt
wget https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest+.txt
cd ..
```

Train the models:
```bash
PYTHONPATH=src python src/train.py
```

Run the dashboard:
```bash
PYTHONPATH=src python dashboard/app.py
```

Open `http://127.0.0.1:5000` and login with `admin / admin123`

### Option 2: Docker

```bash
sudo docker build -t nids-app .
sudo docker run -p 5000:5000 -e PYTHONPATH=src nids-app
```

Open `http://127.0.0.1:5000`

## Tech Stack

- Python 3.11
- scikit-learn, XGBoost, TensorFlow/Keras
- imbalanced-learn (SMOTE)
- Flask
- SQLite
- Chart.js
- Docker

## Team

- Asmaa Hamdy
- Sohila Mahmoud
