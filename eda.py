import pandas as pd

df = pd.read_csv('DATASET/Letterbox Movie Classification Dataset.csv')

print("Shape:", df.shape)
print("\nFirst 3 rows:")
print(df.head(3))
print("\nColumn names:")
print(df.columns.tolist())
print("\nMissing values:")
print(df.isnull().sum())
print("\nRating stats:")
print(df['Average_rating'].describe())