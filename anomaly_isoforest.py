"""
CSV Metrics Anomaly Detector (IsolationForest)
- Reads a CSV of numeric columns, flags anomalies, and plots one selected column with anomalies highlighted
Usage:
  python 06_anomaly_isoforest.py data.csv --column cpu
Dependencies: scikit-learn, pandas, matplotlib, numpy
"""
import argparse, pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

p = argparse.ArgumentParser()
p.add_argument("csv"); p.add_argument("--column", required=True)
args = p.parse_args()
df = pd.read_csv(args.csv).select_dtypes(include=[np.number]).dropna()
model = IsolationForest(contamination=0.05, random_state=42).fit(df.values)
scores = model.decision_function(df.values)
df['anomaly'] = model.predict(df.values)  # -1 anomaly, 1 normal
plt.figure()
y = df[args.column].values
plt.plot(y)
an_idx = np.where(df['anomaly'] == -1)[0]
plt.scatter(an_idx, y[an_idx])
plt.title(f"Anomalies on {args.column}")
plt.show()
print("Total anomalies:", (df['anomaly']==-1).sum())
