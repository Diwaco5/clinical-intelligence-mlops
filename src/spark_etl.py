# Run this install line once if PySpark is not already active in your Colab runtime:
# !pip install -q pyspark

import os
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# ==========================================
# 1. INITIALIZE SPARK SESSION (Databricks-Compatible)
# ==========================================
spark = (
    SparkSession.builder
    .appName("ClinicalIntelligence-Medallion-ETL")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")
print(f"Spark Session Active (v{spark.version})")

# ==========================================
# 2. GENERATE BRONZE DATA (Longitudinal Patient Vitals)
# ==========================================
np.random.seed(42)
n_patients = 150
hours = 24
records = []

for pid in range(1, n_patients + 1):
    # ~20% of patients develop acute clinical deterioration (sepsis trajectory)
    is_high_risk = int(np.random.rand() < 0.20)
    base_hr = np.random.uniform(72, 88)
    base_map = np.random.uniform(78, 92)      # Mean Arterial Pressure (mmHg)
    base_lactate = np.random.uniform(0.9, 1.4)

    for hr in range(hours):
        drift = (hr / 24.0) if is_high_risk else 0.0
        hr_val = base_hr + (28.0 * drift) + np.random.normal(0, 3.0)
        map_val = base_map - (20.0 * drift) + np.random.normal(0, 2.5)
        lac_val = base_lactate + (2.4 * (drift ** 1.5)) + np.random.normal(0, 0.12)

        records.append({
            "patient_id": f"PT_{pid:04d}",
            "hour": hr,
            "heart_rate": round(max(45.0, hr_val), 1),
            "map_mmhg": round(max(40.0, map_val), 1),
            "lactate_mmol": round(max(0.4, lac_val), 2),
            "deterioration_label": is_high_risk,
        })

os.makedirs("data/bronze", exist_ok=True)
bronze_pdf = pd.DataFrame(records)
bronze_pdf.to_parquet("data/bronze/patient_vitals_bronze.parquet", index=False)

bronze_df = spark.read.parquet("data/bronze/patient_vitals_bronze.parquet")
print(f"Bronze Layer Loaded: {bronze_df.count()} rows across {n_patients} patients")

# ==========================================
# 3. SILVER LAYER: SCHEMA CLEANING & PHYSIOLOGICAL GUARDRAILS
# ==========================================
silver_df = (
    bronze_df
    .dropna(subset=["patient_id", "hour", "heart_rate", "map_mmhg", "lactate_mmol"])
    .filter((F.col("heart_rate").between(30, 220)) & (F.col("map_mmhg").between(25, 180)))
    # Clinical Shock Index proxy: Heart Rate / Mean Arterial Pressure
    .withColumn("shock_index", F.round(F.col("heart_rate") / F.col("map_mmhg"), 3))
)

os.makedirs("data/silver", exist_ok=True)
silver_df.write.mode("overwrite").parquet("data/silver/patient_vitals_silver.parquet")

# ==========================================
# 4. GOLD LAYER: LEAK-FREE ROLLING 6-HOUR WINDOW FEATURES
# ==========================================
# Partition by patient, ordered strictly by hour (rowsBetween -5 to 0 = 6-hour causal window)
w_6h = Window.partitionBy("patient_id").orderBy("hour").rowsBetween(-5, 0)
w_lag1 = Window.partitionBy("patient_id").orderBy("hour")

gold_df = (
    silver_df
    .withColumn("hr_6h_mean", F.round(F.avg("heart_rate").over(w_6h), 2))
    .withColumn("hr_6h_max", F.round(F.max("heart_rate").over(w_6h), 2))
    .withColumn("map_6h_min", F.round(F.min("map_mmhg").over(w_6h), 2))
    .withColumn("lactate_6h_mean", F.round(F.avg("lactate_mmol").over(w_6h), 3))
    .withColumn("shock_index_6h_mean", F.round(F.avg("shock_index").over(w_6h), 3))
    # 1-hour rate of change (delta) for lactate and heart rate
    .withColumn("lactate_1h_delta", F.round(F.col("lactate_mmol") - F.lag("lactate_mmol", 1).over(w_lag1), 3))
    .withColumn("hr_1h_delta", F.round(F.col("heart_rate") - F.lag("heart_rate", 1).over(w_lag1), 2))
    .fillna({"lactate_1h_delta": 0.0, "hr_1h_delta": 0.0})
)

os.makedirs("data/gold", exist_ok=True)
gold_df.write.mode("overwrite").parquet("data/gold/patient_features_gold.parquet")

print("\nGold Layer Schema & Sample Rolling Features (PT_0001):")
gold_df.filter(F.col("patient_id") == "PT_0001").select(
    "patient_id", "hour", "heart_rate", "hr_6h_mean", "map_6h_min", "lactate_mmol", "lactate_6h_mean", "shock_index", "deterioration_label"
).show(8, truncate=False)
