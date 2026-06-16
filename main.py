import fastf1
import pandas as pd

all_laps = []

races = [
    (2023, 'Bahrain'),
    (2023, 'Monaco'),
    (2023, 'Monza'),
    (2024, 'Bahrain'),
    (2024, 'Monaco'),
]

for year, race in races:
    print(f"Loading{year} {race}...")
    session = fastf1.get_session(year,race,'R')
    session.load(telemetry = False)
    laps = session.laps[['Driver','LapTime','LapNumber','Compound','TyreLife']]
    laps['Year'] = year
    laps['Race'] = race
    all_laps.append(laps)

df = pd.concat(all_laps)
df = df.dropna()
df['LapTimeSeconds'] = df['LapTime'].dt.total_seconds()

print(df.shape)
print(df['Race'].value_counts())
print(df['Driver'].value_counts())
print(df.head())
df.to_csv('f1_laps.csv',index = False)
print("Saved!")

avg_laptimes = df.groupby('Driver')['LapTimeSeconds'].mean().sort_values()

print("Average Lap Times by Driver:")
print(avg_laptimes)

print("\n Fastest Driver per Race:")
print(df.groupby(['Race','Driver'])['LapTimeSeconds'].mean().groupby('Race').idxmin())
print(df.groupby('Driver')['LapTimeSeconds'].count().sort_values())
