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

#Encode categorical variables part_time_job, extracurricular_activities, gender to 0 & 1
df['part_time_job_encoded'] = df['part_time_job'].map({True: 1, False: 0})

df['extracurricular_encoded'] = df['extracurricular_activities'].map({True: 1, False: 0})

df['gender_encoded'] = df['gender'].map({'male': 1, 'female': 0})

print(df.head())

#Create Performance Level

