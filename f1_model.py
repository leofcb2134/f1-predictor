import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv('f1_laps.csv')

le = LabelEncoder()
df['Driver'] = le.fit_transform(df['Driver'])
df['Compound'] = le.fit_transform(df['Compound'])
df['Race'] = le.fit_transform(df['Race'])

x = df[['Driver', 'LapNumber', 'Compound','TyreLife','Year','Race']]
y = df['LapTimeSeconds']

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)

model = RandomForestRegressor(n_estimators = 100, random_state = 42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
print(f"Mean Absolute Error: {mae:.2f} seconds")

import matplotlib.pyplot as plt
import numpy as np

features = ['Driver','LapNumber','Compound','TyreLife','Year','Race']
importance = model.feature_importances_

plt.barh(features, importance)
plt.title("F1 Lap Time - Feature Importance")
plt.tight_layout()
plt.savefig("f1_feature_importance.png")
plt.show()

import pickle

with open('f1_laptime_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("F1 model saved!")