import pandas as pd

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/energy.csv", encoding="latin1")

# =========================
# BASIC PREVIEW
# =========================
print("===== HEAD =====")
print(df.head())

# =========================
# DATA INFO
# =========================
print("\n===== INFO =====")
print(df.info())

# =========================
# NULL VALUES
# =========================
print("\n===== NULL VALUES =====")
print(df.isnull().sum())

# =========================
# UNIQUE VALUES
# =========================
print("\n===== UNIQUE VALUES =====")
for col in df.columns:
    print(f"\nColumn: {col}")
    print("Unique count:", df[col].nunique())
    print("Unique values:", df[col].unique())
