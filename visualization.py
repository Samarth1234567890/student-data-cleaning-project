import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("cleaned_data.csv")

sns.set(style="whitegrid")

print(df.columns)

numeric_col = df.select_dtypes(include='number').columns[0]

plt.figure(figsize=(8,5))

sns.histplot(df[numeric_col], kde=True)

plt.title(f"Distribution of {numeric_col}")

plt.show()

plt.figure(figsize=(8,6))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()

plt.figure(figsize=(8,5))

sns.boxplot(x=df[numeric_col])

plt.title(f"Boxplot of {numeric_col}")
plt.show()