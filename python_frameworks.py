import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the data
try:
    df = pd.read_csv('metadata.csv', low_memory=False)
    print("Data loaded successfully.")
except FileNotFoundError:
    print("Error: The 'metadata.csv' file was not found. Please download it and place it in the same directory.")
    exit()

# Examine the DataFrame
print(f"\nDataFrame dimensions: {df.shape}")
print("\nFirst 5 rows of the dataset:")
print(df.head())

# Get column data types and check for missing values
print("\nDataFrame Info:")
df.info()

# Generate basic statistics for numerical columns
print("\nDescriptive statistics:")
print(df.describe())

# Identify columns with many missing values
missing_values_count = df.isnull().sum()
print("\nMissing values per column:")
print(missing_values_count[missing_values_count > 0].sort_values(ascending=False))

# Drop columns that are not needed for this analysis and have many missing values
df_cleaned = df.drop(columns=['doi', 'pmcid', 'pubmed_id', 'cord_uid', 'sha', 'license'], errors='ignore')

# Handle missing values in important columns
# Fill missing abstracts with a placeholder
df_cleaned['abstract'].fillna('No abstract available', inplace=True)

# Convert 'publish_time' to datetime format
df_cleaned['publish_time'] = pd.to_datetime(df_cleaned['publish_time'], errors='coerce')

# Extract year from 'publish_time'
df_cleaned['publish_year'] = df_cleaned['publish_time'].dt.year

# Create a new column for abstract word count
df_cleaned['abstract_word_count'] = df_cleaned['abstract'].apply(lambda x: len(str(x).split()))

# Drop rows with invalid years
df_cleaned.dropna(subset=['publish_year'], inplace=True)
df_cleaned['publish_year'] = df_cleaned['publish_year'].astype(int)

# Print the shape of the cleaned dataset
print(f"\nShape of cleaned DataFrame: {df_cleaned.shape}")

# Set up a figure for the plots
sns.set_style("whitegrid")
plt.style.use('seaborn-v0_8-whitegrid')

# Analysis 1: Publications over time
publications_by_year = df_cleaned['publish_year'].value_counts().sort_index()

# Visualization 1: Line chart of publications over time
plt.figure(figsize=(10, 6))
publications_by_year.plot(kind='line', marker='o', color='skyblue')
plt.title('Number of Publications Over Time')
plt.xlabel('Publication Year')
plt.ylabel('Number of Papers')
plt.grid(True)
plt.show()

# Analysis 2: Top publishing journals
top_journals = df_cleaned['journal'].value_counts().nlargest(10)

# Visualization 2: Bar chart of top publishing journals
plt.figure(figsize=(12, 8))
sns.barplot(x=top_journals.values, y=top_journals.index, palette='viridis')
plt.title('Top 10 Journals by Number of Publications')
plt.xlabel('Number of Papers')
plt.ylabel('Journal')
plt.show()

# Analysis 3 & Visualization 3: Distribution of paper counts by source
# Source is a categorical column and its distribution can show which platforms have the most papers
source_counts = df_cleaned['source_x'].value_counts()
plt.figure(figsize=(10, 6))
sns.barplot(x=source_counts.index, y=source_counts.values, palette='plasma')
plt.title('Distribution of Papers by Source')
plt.xlabel('Source')
plt.ylabel('Number of Papers')
plt.xticks(rotation=45)
plt.show()

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO

@st.cache_data
def load_data():
    try:
        df = pd.read_csv('metadata.csv', low_memory=False)
        df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
        df['publish_year'] = df['publish_time'].dt.year
        df.dropna(subset=['publish_year'], inplace=True)
        df['publish_year'] = df['publish_year'].astype(int)
        return df
    except FileNotFoundError:
        st.error("Error: The 'metadata.csv' file was not found. Please download it and place it in the same directory.")
        return None

st.title("CORD-19 Data Explorer")
st.write("A simple, interactive exploration of COVID-19 research papers using Streamlit.")

df = load_data()

if df is not None:
    # Sidebar for filters
    st.sidebar.header("Filter Options")
    min_year, max_year = int(df['publish_year'].min()), int(df['publish_year'].max())
    year_range = st.sidebar.slider("Select Year Range", min_year, max_year, (2020, 2021))

    # Filtered DataFrame
    filtered_df = df[(df['publish_year'] >= year_range[0]) & (df['publish_year'] <= year_range[1])]

    st.subheader("Data Sample")
    st.write(filtered_df.head())

    # Plot 1: Publications over time
    st.subheader("Publications by Year")
    publications_by_year = filtered_df['publish_year'].value_counts().sort_index()
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    sns.lineplot(x=publications_by_year.index, y=publications_by_year.values, marker='o', ax=ax1)
    ax1.set_title('Number of Publications Over Time')
    ax1.set_xlabel('Publication Year')
    ax1.set_ylabel('Number of Papers')
    st.pyplot(fig1)

    # Plot 2: Top Journals
    st.subheader("Top Publishing Journals")
    top_journals = filtered_df['journal'].value_counts().nlargest(10)
    fig2, ax2 = plt.subplots(figsize=(12, 8))
    sns.barplot(x=top_journals.values, y=top_journals.index, palette='viridis', ax=ax2)
    ax2.set_title(f'Top 10 Journals ({year_range[0]}-{year_range[1]})')
    ax2.set_xlabel('Number of Papers')
    ax2.set_ylabel('Journal')
    st.pyplot(fig2)