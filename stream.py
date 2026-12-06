import os
import pandas as pd
import time

base_dir = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(base_dir, "ai4i2020.csv"))

sensor_cols = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure"
]

print("Starting live industrial sensor stream simulator \n")

try:
    for index, row in df[sensor_cols].iterrows():
        print(f"[Reading #{index + 1}] {row.to_dict()}")
        time.sleep(0.5) 
except KeyboardInterrupt:
    print("\nStream stopped by user.")
