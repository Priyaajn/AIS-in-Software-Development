import pandas as pd
import numpy as np
import os

os.makedirs("data", exist_ok=True)

# Generate synthetic malware dataset
benign = np.random.normal(0, 1, (80, 5))
malware = np.random.normal(2, 1, (20, 5))

X = np.vstack((benign, malware))
y = np.array([0]*80 + [1]*20)

columns = [f'feature_{i}' for i in range(1, 6)] + ['label']
df = pd.DataFrame(np.hstack([X, y.reshape(-1, 1)]), columns=columns)

df.to_csv("data/dataset.csv", index=False)
print("✅ Dataset generated successfully at data/dataset.csv")
