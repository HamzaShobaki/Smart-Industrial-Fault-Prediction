import pandas as pd
import time

# تحميل البيانات
df = pd.read_csv("data/ai4i2020.csv")  # عدّل المسار إذا كان الملف في نفس المجلد

# الأعمدة التي تمثل قراءات الحساسات
sensor_cols = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure"
]

print("Starting live industrial sensor stream simulator... (Press Ctrl+C to stop)\n")

try:
    for index, row in df[sensor_cols].head(20).iterrows():  # يعرض أول 20 قراءة للتجربة
        reading = row.to_dict()
        print(f"[Reading #{index + 1}] {reading}")
        time.sleep(0.5)  # تأخير نصف ثانية لمحاكاة الحساس الحقيقي
except KeyboardInterrupt:
    print("\nStream stopped by user.")