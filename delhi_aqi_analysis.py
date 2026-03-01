# ==========================================
# DELHI AIR POLLUTION ANALYSIS (FINAL)
# Dataset Columns:
# date, co, no, no2, o3, so2, pm2_5, pm10, nh3
# ==========================================

print("\nDelhi Air Pollution Analysis Started...\n")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import f_oneway
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("delhiaqi.csv")

print("Dataset Loaded Successfully!")
print("\nColumns in dataset:")
print(df.columns)

print("\nFirst 5 rows:")
print(df.head())

# ==========================================
# 2. DATA PREPARATION
# ==========================================

# Convert date column
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date')

# Extract Year and Month
df['Year'] = df['date'].dt.year
df['Month'] = df['date'].dt.month

# Define Seasons
def get_season(month):
    if month in [12,1,2]:
        return 'Winter'
    elif month in [3,4,5]:
        return 'Summer'
    elif month in [6,7,8,9]:
        return 'Monsoon'
    else:
        return 'Post-Monsoon'

df['Season'] = df['Month'].apply(get_season)

# IMPORTANT:
# Since AQI column is not present,
# we use PM2.5 as AQI proxy
df['AQI'] = df['pm2_5']

print("\nAQI column created using PM2.5")

# ==========================================
# 3. DESCRIPTIVE STATISTICS
# ==========================================

print("\nDescriptive Statistics:")
print(df.describe())

# ==========================================
# 4. TIME SERIES ANALYSIS
# ==========================================

plt.figure(figsize=(12,6))
plt.plot(df['date'], df['AQI'])
plt.title("PM2.5 Trend Over Time - Delhi")
plt.xlabel("Date")
plt.ylabel("PM2.5 (AQI Proxy)")
plt.xticks(rotation=45)
plt.show()

# ==========================================
# 5. SEASONAL ANALYSIS
# ==========================================

plt.figure(figsize=(8,5))
sns.boxplot(data=df, x='Season', y='AQI')
plt.title("Seasonal Variation of PM2.5")
plt.show()

# ==========================================
# 6. CORRELATION MATRIX
# ==========================================

pollutants = ['co','no','no2','o3','so2','pm2_5','pm10','nh3']

plt.figure(figsize=(10,7))
corr = df[pollutants].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Pollutant Correlation Matrix")
plt.show()

print("\nCorrelation with PM2.5:")
print(corr['pm2_5'].sort_values(ascending=False))

# ==========================================
# 7. MULTIPLE LINEAR REGRESSION
# ==========================================

X = df[['co','no','no2','o3','so2','pm10','nh3']]
y = df['AQI']

X = X.fillna(X.mean())

X_sm = sm.add_constant(X)
model = sm.OLS(y, X_sm).fit()

print("\nMultiple Linear Regression Summary:")
print(model.summary())

# ==========================================
# 8. ANOVA - SEASONAL DIFFERENCE
# ==========================================

groups = [group['AQI'].dropna() for name, group in df.groupby('Season')]

f_stat, p_val = f_oneway(*groups)

print("\nANOVA Seasonal Test Results:")
print("F-Statistic:", f_stat)
print("P-Value:", p_val)

if p_val < 0.05:
    print("Significant seasonal difference detected.")
else:
    print("No significant seasonal difference.")

# ==========================================
# 9. YEARLY TREND
# ==========================================

yearly_avg = df.groupby('Year')['AQI'].mean()

plt.figure(figsize=(8,5))
yearly_avg.plot(kind='bar')
plt.title("Average PM2.5 by Year")
plt.ylabel("Average PM2.5")
plt.show()

print("\nDelhi Air Pollution Analysis Completed Successfully!")
input("\nPress Enter to exit...")