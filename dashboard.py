import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.title("Student Data Dashboard")

df = pd.read_csv("cleaned_data.csv")
st.subheader("Dataset Preview")
st.write(df.head())

st.subheader("Dataset Shape")
st.write(df.shape)

numeric_cols = df.select_dtypes(include='number').columns

selected_col = st.selectbox(
    "Select Numeric Column",
    numeric_cols
)

st.subheader(f"Distribution of {selected_col}")

fig, ax = plt.subplots(figsize=(8,5))

sns.histplot(df[selected_col], kde=True, ax=ax)

st.pyplot(fig)

st.subheader("Correlation Heatmap")

fig2, ax2 = plt.subplots(figsize=(8,6))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm",
    ax=ax2
)

st.pyplot(fig2)

st.subheader(f"Boxplot of {selected_col}")

fig3, ax3 = plt.subplots(figsize=(8,4))

sns.boxplot(x=df[selected_col], ax=ax3)

st.pyplot(fig3)