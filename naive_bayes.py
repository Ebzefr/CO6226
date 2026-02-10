import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv('student-scores.csv')
print(df.head())

#---------PREPROCESSING-----------#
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
    if score >= 80:
        return 'High'
    elif score >= 60:
        return 'Medium'
    else:
        return 'Low'

df['performance_level'] = df['average_score'].apply(categorize_performance)
print(df.head())

#Data Analysis
print("\nDATA DISTRIBUTION")
print("Performance Level Counts:")
print(df['performance_level'].value_counts())
print("\nPerformance Level Percentages:")
print(df['performance_level'].value_counts(normalize=True) * 100)

print("\nFEATURE STATISTICS")
print(f"Students with part-time job: {df['part_time_job_encoded'].sum()} ({df['part_time_job_encoded'].mean()*100:.1f}%)")
print(f"Students in extracurricular activities: {df['extracurricular_encoded'].sum()} ({df['extracurricular_encoded'].mean()*100:.1f}%)")
print(f"Average absence days: {df['absence_days'].mean():.1f}")
print(f"Average study hours per week: {df['weekly_self_study_hours'].mean():.1f}")

# Select features for classification
feature_columns = ['part_time_job_encoded', 'absence_days', 
                   'extracurricular_encoded', 'weekly_self_study_hours', 
                   'gender_encoded']

# Prepare X (features) and y (target)
X = df[feature_columns].values
y = df['performance_level'].values
print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)

#---------TRAIN-TEST SPLIT -----------#
