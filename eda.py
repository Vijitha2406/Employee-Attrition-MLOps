
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create artifacts folder
os.makedirs("artifacts", exist_ok=True)

# 1. Load dataset
df = pd.read_csv("set2_employee_attrition.csv")

# 2. Display first five records
print("\nFIRST FIVE RECORDS:")
print(df.head())

# 3. Dataset shape
print("\nDATASET SHAPE:")
print(df.shape)

# 4. Column names
print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# 5. Data types
print("\nDATA TYPES:")
print(df.dtypes)

# 6. Summary statistics
print("\nSUMMARY STATISTICS:")
print(df.describe(include="all"))

# 7. Missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# 8. Duplicate records
print("\nDUPLICATE RECORDS:")
print(df.duplicated().sum())

# 9. Attrition distribution
print("\nATTRITION DISTRIBUTION:")
print(df["attrition"].value_counts())

# Plot 1: Attrition distribution
sns.countplot(data=df, x="attrition")
plt.title("Employee Attrition Distribution")
plt.xlabel("Attrition")
plt.ylabel("Number of Employees")
plt.savefig("artifacts/attrition_distribution.png")
plt.show()

# Plot 2: Overtime vs Attrition
sns.countplot(data=df, x="overtime", hue="attrition")
plt.title("Overtime vs Employee Attrition")
plt.xlabel("Overtime")
plt.ylabel("Number of Employees")
plt.savefig("artifacts/overtime_vs_attrition.png")
plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")
