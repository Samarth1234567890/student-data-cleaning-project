import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("student_data.csv")

# Show first rows
print(df.head())

# Remove duplicates
df.drop_duplicates(inplace=True)

# Fill missing numeric values
numeric_cols = df.select_dtypes(include=np.number).columns

for col in numeric_cols:
    df[col].fillna(df[col].mean(), inplace=True)

# Save cleaned dataset
df.to_csv("cleaned_data.csv", index=False)

print("Cleaning completed!")