import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv('student-scores.csv')
print(df.head())

# ---------PREPROCESSING-----------#
# Check for missing values
print(df.isnull().sum())
missing_count = df.isnull().sum().sum()
print(f"\nTotal missing values: {missing_count}")

#Encode categorical variables

#Create Performance Level
