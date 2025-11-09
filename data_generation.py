import pandas as pd
import numpy as np

# Generate synthetic dataset for malware detection
def generate_dataset(n_samples=300):
    np.random.seed(42)

    data = {
        "File_Size_KB": np.random.randint(10, 5000, n_samples),
        "Num_APICalls": np.random.randint(50, 2000, n_samples),
        "CPU_Usage": np.random.uniform(0, 100, n_samples),
        "Memory_Usage": np.random.uniform(10, 4096, n_samples),
        "Network_Activity": np.random.uniform(0, 1, n_samples),
        "System_Calls": np.random.randint(10, 200, n_samples),
        "Permission_Count": np.random.randint(1, 15, n_samples),
        "Encryption_Level": np.random.randint(0, 2, n_samples),
        "Port_Access": np.random.randint(0, 2, n_samples),
        "Registry_Changes": np.random.randint(0, 2, n_samples),
        "File_Modifications": np.random.randint(0, 2, n_samples),
    }

    df = pd.DataFrame(data)
    df["Label"] = np.where(
        (df["CPU_Usage"] > 70)
        | (df["Network_Activity"] > 0.7)
        | (df["Registry_Changes"] == 1),
        1,
        0,
    )

    return df

# Save dataset
if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("malware_dataset.csv", index=False)
    print("✅ Dataset generated successfully and saved as 'malware_dataset.csv'")
    print(df.head())
