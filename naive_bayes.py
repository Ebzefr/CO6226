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

# Encode categorical variables part_time_job, extracurricular_activities, gender to 0 & 1
df['part_time_job_encoded'] = df['part_time_job'].map({True: 1, False: 0})

df['extracurricular_encoded'] = df['extracurricular_activities'].map({True: 1, False: 0})

df['gender_encoded'] = df['gender'].map({'male': 1, 'female': 0})

print(df.head())

# Calculate average score for each student
score_columns = ['math_score', 'history_score', 'physics_score', 
                 'chemistry_score', 'biology_score', 'english_score', 
                 'geography_score']

df['average_score'] = df[score_columns].mean(axis=1)
print(df.head())

# Create Performance Level
def categorize_performance(score):
    if score >= 70:
        return 'High'
    elif score >= 50:
        return 'Medium'
    else:
        return 'Low'

df['performance_level'] = df['average_score'].apply(categorize_performance)
print(df.head())

