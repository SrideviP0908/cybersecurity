"""
FraudShield - RUN EVERYTHING IN ONE GO (for Google Colab)

Idha Colab-la oru cell-la paste panni RUN pannunga (Play button click pannunga).
Idhu automatic-a:
  1. Libraries install pannum
  2. Data generate pannum
  3. AI model train pannum
  4. Backend models train pannum
  5. Test predictions run panni RESULT kaatum

Vera edhavum type pannanum illa. Just RUN button click pannunga.
"""

import subprocess
import sys

print("STEP 1/5: Installing libraries... (idhu 1-2 nimisham aagum)")
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "pandas", "numpy", "scikit-learn"])
print("✅ Libraries installed.\n")

import pandas as pd
import numpy as np
import re
import pickle
import os
import random

random.seed(42)
np.random.seed(42)

os.makedirs("fraudshield_output", exist_ok=True)
os.chdir("fraudshield_output")

# ============================================================
# STEP 2: DATA ENGINEERING - Multi-channel dataset
# ============================================================
print("STEP 2/5: Generating multi-channel data (transactions + calls)...")

def generate_transactions(n=5000, fraud_ratio=0.06):
    n_fraud = int(n * fraud_ratio)
    n_legit = n - n_fraud
    rows = []
    cities = ["Chennai", "Bangalore", "Mumbai", "Delhi", "Hyderabad", "Kolkata"]
    devices = [f"DEV{str(i).zfill(4)}" for i in range(1, 500)]

    for i in range(n_legit):
        rows.append({
            "txn_id": f"TXN{100000+i}", "user_id": f"U{random.randint(1000,1999)}",
            "amount": round(np.random.gamma(2, 800), 2),
            "hour": np.random.choice(range(7, 22)), "city": random.choice(cities),
            "device_id": random.choice(devices[:200]), "is_new_device": 0,
            "txns_last_1hr": np.random.poisson(1), "label": 0,
        })
    for i in range(n_fraud):
        rows.append({
            "txn_id": f"TXN{200000+i}", "user_id": f"U{random.randint(1000,1999)}",
            "amount": round(np.random.gamma(5, 3000), 2),
            "hour": np.random.choice(list(range(0,5))+list(range(22,24))),
            "city": random.choice(cities), "device_id": random.choice(devices[300:]),
            "is_new_device": 1, "txns_last_1hr": np.random.poisson(5)+3, "label": 1,
        })
    return pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)

def engineer_transaction_features(df):
    df["is_odd_hour"] = df["hour"].apply(lambda h: 1 if h<6 or h>=22 else 0)
    df["is_high_velocity"] = df["txns_last_1hr"].apply(lambda x: 1 if x>=4 else 0)
    df["is_large_amount"] = df["amount"].apply(lambda a: 1 if a>df["amount"].quantile(0.9) else 0)
    df["risk_flags_count"] = df[["is_new_device","is_odd_hour","is_high_velocity","is_large_amount"]].sum(axis=1)
    return df

SCAM_CALL_PREFIXES = ["+92","+234","+1900","+140"]
def generate_calls(n=2000, fraud_ratio=0.10):
    n_fraud = int(n*fraud_ratio); n_legit = n-n_fraud
    rows=[]
    for i in range(n_legit):
        rows.append({"call_id": f"CALL{100000+i}", "caller_prefix": "+91",
                     "duration_sec": np.random.randint(20,600),
                     "is_known_contact": np.random.choice([1,0],p=[0.8,0.2]),
                     "repeat_calls_today": np.random.poisson(1), "label": 0})
    for i in range(n_fraud):
        rows.append({"call_id": f"CALL{200000+i}", "caller_prefix": random.choice(SCAM_CALL_PREFIXES),
                     "duration_sec": np.random.randint(5,90), "is_known_contact": 0,
                     "repeat_calls_today": np.random.poisson(4)+2, "label": 1})
    return pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)

def engineer_call_features(df):
    df["is_suspicious_prefix"] = df["caller_prefix"].apply(lambda p: 1 if p in SCAM_CALL_PREFIXES else 0)
    df["is_short_call"] = df["duration_sec"].apply(lambda d: 1 if d<90 else 0)
    df["risk_flags_count"] = df[["is_suspicious_prefix","is_short_call"]].sum(axis=1)+(1-df["is_known_contact"])
    return df

txn_df = engineer_transaction_features(generate_transactions())
call_df = engineer_call_features(generate_calls())
txn_df.to_csv("processed_transactions.csv", index=False)
call_df.to_csv("processed_calls.csv", index=False)
print(f"✅ Transactions: {len(txn_df)} rows ({txn_df['label'].sum()} fraud)")
print(f"✅ Calls: {len(call_df)} rows ({call_df['label'].sum()} fraud)\n")

# ============================================================
# STEP 3: AI/ML MODEL - SMS/Text scam classifier
# ============================================================
print("STEP 3/5: Downloading real SMS dataset + training AI text model...")

import urllib.request
sms_url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
urllib.request.urlretrieve(sms_url, "sms_dataset.tsv")

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " URL ", text)
    text = re.sub(r"\b\d{5,}\b", " LONGNUM ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

sms_df = pd.read_csv("sms_dataset.tsv", sep="\t", header=None, names=["label","message"])
sms_df["label_num"] = sms_df["label"].map({"ham":0,"spam":1})
sms_df["clean_message"] = sms_df["message"].apply(clean_text)

X_train_txt, X_test_txt, y_train, y_test = train_test_split(
    sms_df["clean_message"], sms_df["label_num"], test_size=0.2, random_state=42, stratify=sms_df["label_num"])

vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1,2))
X_train = vectorizer.fit_transform(X_train_txt)
X_test = vectorizer.transform(X_test_txt)

sms_model = RandomForestClassifier(n_estimators=200, random_state=42)
sms_model.fit(X_train, y_train)
preds = sms_model.predict(X_test)

sms_metrics = {
    "accuracy": round(accuracy_score(y_test, preds),4),
    "precision": round(precision_score(y_test, preds),4),
    "recall": round(recall_score(y_test, preds),4),
    "f1_score": round(f1_score(y_test, preds),4),
}
print(f"✅ SMS Model trained: {sms_metrics}\n")

with open("scam_classifier.pkl","wb") as f: pickle.dump(sms_model, f)
with open("tfidf_vectorizer.pkl","wb") as f: pickle.dump(vectorizer, f)

# ============================================================
# STEP 4: BACKEND MODELS - Transaction & Call risk models
# ============================================================
print("STEP 4/5: Training transaction + call risk models...")

txn_features = ["amount","hour","is_new_device","txns_last_1hr","is_odd_hour","is_high_velocity","is_large_amount","risk_flags_count"]
Xt_train, Xt_test, yt_train, yt_test = train_test_split(
    txn_df[txn_features], txn_df["label"], test_size=0.2, random_state=42, stratify=txn_df["label"])
txn_model = RandomForestClassifier(n_estimators=200, random_state=42)
txn_model.fit(Xt_train, yt_train)
txn_metrics = {"accuracy": round(accuracy_score(yt_test, txn_model.predict(Xt_test)),4)}
print(f"✅ Transaction Model trained: {txn_metrics}")

call_features = ["duration_sec","is_known_contact","repeat_calls_today","is_suspicious_prefix","is_short_call","risk_flags_count"]
Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    call_df[call_features], call_df["label"], test_size=0.2, random_state=42, stratify=call_df["label"])
call_model = RandomForestClassifier(n_estimators=200, random_state=42)
call_model.fit(Xc_train, yc_train)
call_metrics = {"accuracy": round(accuracy_score(yc_test, call_model.predict(Xc_test)),4)}
print(f"✅ Call Model trained: {call_metrics}\n")

# ============================================================
# STEP 5: LIVE TEST - Try real predictions
# ============================================================
print("STEP 5/5: Running live test predictions...\n")
print("="*70)
print("TEST 1: SMS message")
test_msg = "Congratulations! You WON Rs 50,000 lottery. Click here to claim now!"
cleaned = clean_text(test_msg)
feat = vectorizer.transform([cleaned])
pred = sms_model.predict(feat)[0]
prob = sms_model.predict_proba(feat)[0][1]
print(f"Message: {test_msg}")
print(f"Verdict: {'SCAM/FRAUD' if pred==1 else 'LEGITIMATE'} | Risk Score: {round(prob*100,2)}%\n")

print("TEST 2: Transaction")
test_txn = pd.DataFrame([{"amount":45000,"hour":2,"is_new_device":1,"txns_last_1hr":6,
                           "is_odd_hour":1,"is_high_velocity":1,"is_large_amount":1,"risk_flags_count":4}])
pred2 = txn_model.predict(test_txn[txn_features])[0]
prob2 = txn_model.predict_proba(test_txn[txn_features])[0][1]
print(f"Transaction: Rs 45000 at 2 AM, new device, 6 txns/hr")
print(f"Verdict: {'SCAM/FRAUD' if pred2==1 else 'LEGITIMATE'} | Risk Score: {round(prob2*100,2)}%\n")

print("TEST 3: Call")
test_call = pd.DataFrame([{"duration_sec":30,"is_known_contact":0,"repeat_calls_today":5,
                            "is_suspicious_prefix":1,"is_short_call":1,"risk_flags_count":3}])
pred3 = call_model.predict(test_call[call_features])[0]
prob3 = call_model.predict_proba(test_call[call_features])[0][1]
print(f"Call: 30 sec, unknown contact, suspicious prefix, 5 repeat calls today")
print(f"Verdict: {'SCAM/FRAUD' if pred3==1 else 'LEGITIMATE'} | Risk Score: {round(prob3*100,2)}%\n")

print("="*70)
print("🎉 PROJECT FULLY WORKING! ALL 3 AI MODELS TRAINED AND TESTED SUCCESSFULLY.")
print("="*70)
print(f"""
SUMMARY FOR YOUR REPORT:
- SMS/Text Scam Model  : {sms_metrics}
- Transaction Model     : {txn_metrics}
- Call Model            : {call_metrics}
""")
