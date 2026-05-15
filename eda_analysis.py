import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv('Titanic-Dataset.csv')

# Display first 5 rows
print("FIRST 5 ROWS:")
print(df.head())

# Dataset information
print("\nDATASET INFO:")
print(df.info())

# Statistical summary
print("\nSTATISTICAL SUMMARY:")
print(df.describe())

# Missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Survival count graph
sns.countplot(x='Survived', data=df)
plt.title('Survival Count')
plt.show()

# Gender vs survival
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title('Gender vs Survival')
plt.show()

# Passenger class vs survival
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title('Passenger Class vs Survival')
plt.show()

# Age distribution
sns.histplot(df['Age'].dropna(), bins=30)
plt.title('Age Distribution')
plt.show()