import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder



print("\n===========================================")
print("AI JOB MARKET DATA ANALYTICS PROJECT")
print("===========================================\n")


  
# STEP 1 — LOAD DATASET
  

print("Loading Dataset...\n")

# Load Excel Dataset
# Make sure AI_Job_Market.xlsx is in the same folder

df = pd.read_excel("AI_Job_Market.xlsx")


  
# STEP 2 — DISPLAY DATASET INFORMATION
  

print("FIRST 5 ROWS OF DATASET\n")
print(df.head())

print("\n===========================================\n")

print("DATASET INFORMATION\n")
print(df.info())

print("\n===========================================\n")

print("STATISTICAL SUMMARY\n")
print(df.describe(include='all'))


  
# STEP 3 — CHECK MISSING VALUES
  

print("\nCHECKING MISSING VALUES\n")
print(df.isnull().sum())


  
# STEP 4 — REMOVE DUPLICATES
  

print("\nCHECKING DUPLICATE VALUES\n")
print("Duplicate Rows:", df.duplicated().sum())

# Remove duplicates

df.drop_duplicates(inplace=True)

print("Duplicates Removed Successfully\n")


  
# STEP 5 — DATA CLEANING
  

print("DATA CLEANING STARTED...\n")

# Fill missing values if any

df.fillna("Unknown", inplace=True)

print("Missing Values Handled Successfully\n")


  
# STEP 6 — EXPLORATORY DATA ANALYSIS (EDA)
  

print("===========================================")
print("EXPLORATORY DATA ANALYSIS")
print("===========================================\n")


  
# ANALYSIS 1 — MOST COMMON JOB TITLES
  

print("TOP JOB TITLES\n")
print(df['job_title'].value_counts())

plt.figure(figsize=(10, 6))
df['job_title'].value_counts().plot(kind='bar')

plt.title("Top AI Job Roles")
plt.xlabel("Job Title")
plt.ylabel("Count")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


  
# ANALYSIS 2 — REMOTE WORK DISTRIBUTION
  

print("\nREMOTE WORK DISTRIBUTION\n")
print(df['remote_type'].value_counts())

plt.figure(figsize=(7, 7))
df['remote_type'].value_counts().plot(
    kind='pie',
    autopct='%1.1f%%'
)

plt.title("Remote Work Distribution")
plt.ylabel("")

plt.tight_layout()
plt.show()


  
# ANALYSIS 3 — EXPERIENCE LEVEL DISTRIBUTION
  

print("\nEXPERIENCE LEVEL DISTRIBUTION\n")
print(df['experience_level'].value_counts())

plt.figure(figsize=(8, 5))
sns.countplot(x='experience_level', data=df)

plt.title("Experience Level Distribution")
plt.xlabel("Experience Level")
plt.ylabel("Count")

plt.tight_layout()
plt.show()


  
# ANALYSIS 4 — COUNTRY-WISE JOB DISTRIBUTION
  

print("\nCOUNTRY-WISE JOB DISTRIBUTION\n")
print(df['country'].value_counts())

plt.figure(figsize=(10, 6))
df['country'].value_counts().plot(kind='bar')

plt.title("Country-wise AI Jobs")
plt.xlabel("Country")
plt.ylabel("Count")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


  
# ANALYSIS 5 — COMPANY INDUSTRY DISTRIBUTION
  

print("\nCOMPANY INDUSTRY DISTRIBUTION\n")
print(df['company_industry'].value_counts())

plt.figure(figsize=(10, 6))
df['company_industry'].value_counts().plot(kind='bar')

plt.title("Company Industry Distribution")
plt.xlabel("Industry")
plt.ylabel("Count")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


  
# ANALYSIS 6 — YEARS OF EXPERIENCE DISTRIBUTION
  

plt.figure(figsize=(8, 5))
plt.hist(df['years_experience'], bins=10)

plt.title("Years of Experience Distribution")
plt.xlabel("Years of Experience")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()


  
# ANALYSIS 7 — PYTHON SKILL ANALYSIS
  

print("\nPYTHON SKILL ANALYSIS\n")

python_jobs = df['skills_python'].sum()

print("Total Jobs Requiring Python:", python_jobs)

labels = ['Python Required', 'Python Not Required']
values = [python_jobs, len(df) - python_jobs]

plt.figure(figsize=(7, 7))
plt.pie(values, labels=labels, autopct='%1.1f%%')

plt.title("Python Skill Requirement")

plt.tight_layout()
plt.show()


  
# STEP 7 — CORRELATION HEATMAP
  

print("\nGENERATING CORRELATION HEATMAP...\n")

# Select numeric columns only
numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(8, 6))
sns.heatmap(numeric_df.corr(), annot=True)

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.show()


  
# STEP 8 — MACHINE LEARNING
  

print("===========================================")
print("MACHINE LEARNING MODEL")
print("===========================================\n")

print("Preparing Dataset for Machine Learning...\n")

# Create copy for ML
ml_df = df.copy()


  
# LABEL ENCODING
  

label_encoder = LabelEncoder()

categorical_columns = [
    'job_title',
    'company_size',
    'company_industry',
    'country',
    'remote_type',
    'experience_level',
    'education_level'
]

for column in categorical_columns:
    ml_df[column] = label_encoder.fit_transform(ml_df[column])


  
# FEATURES AND TARGET
  

X = ml_df[[
    'job_title',
    'company_size',
    'company_industry',
    'country',
    'remote_type',
    'years_experience',
    'education_level'
]]

# Predict Python skill requirement

y = ml_df['skills_python']


  
# TRAIN TEST SPLIT
  

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


  
# MODEL TRAINING
  

model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, y_train)

print("Model Trained Successfully\n")


  
# PREDICTIONS
  

predictions = model.predict(X_test)


  
# MODEL EVALUATION
  

accuracy = accuracy_score(y_test, predictions)

print("MODEL ACCURACY:", round(accuracy * 100, 2), "%\n")

print("CLASSIFICATION REPORT\n")
print(classification_report(y_test, predictions))


  
# STEP 9 — BUSINESS INSIGHTS
  

print("===========================================")
print("BUSINESS INSIGHTS")
print("===========================================\n")

# Most common job role
most_common_role = df['job_title'].mode()[0]

print(f"1. Most demanded AI role is: {most_common_role}")

# Most common country
most_common_country = df['country'].mode()[0]

print(f"2. Country with highest AI jobs: {most_common_country}")

# Most common experience level
most_common_exp = df['experience_level'].mode()[0]

print(f"3. Most hiring experience level: {most_common_exp}")

# Remote jobs percentage
remote_percentage = (
    (df['remote_type'] == 'Remote').sum() / len(df)
) * 100

print(f"4. Remote jobs percentage: {round(remote_percentage, 2)}%")

# Python requirement percentage
python_percentage = (python_jobs / len(df)) * 100

print(f"5. Jobs requiring Python: {round(python_percentage, 2)}%")


  
# STEP 10 — SAVE CLEANED DATASET
  

cleaned_file_name = "Cleaned_AI_Job_Market.xlsx"

df.to_excel(cleaned_file_name, index=False)

print("\nCleaned Dataset Saved Successfully")
print(f"Saved File Name: {cleaned_file_name}")

