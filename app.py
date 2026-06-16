from flask import Flask, render_template, request
import pickle
import numpy as np
from sklearn.preprocessing import LabelEncoder
import pandas as pd

app = Flask(__name__)

with open('f1_laptime_model.pkl', 'rb') as f:
    model = pickle.load(f)

df = pd.read_csv('f1_laps.csv')

le_driver = LabelEncoder()
le_compound = LabelEncoder()
le_race = LabelEncoder()

le_driver.fit(df['Driver'])
le_compound.fit(df['Compound'])
le_race.fit(df['Race'])

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        driver = request.form['driver']
        race = request.form['race']
        lap_number = int(request.form['lap_number'])
        compound = request.form['compound']
        tyre_life = int(request.form['tyre_life'])
        year = int(request.form['year'])

        driver_enc = le_driver.transform([driver])[0]
        compound_enc = le_compound.transform([compound])[0]
        race_enc = le_race.transform([race])[0]

        features = [[driver_enc, lap_number, compound_enc, tyre_life, year, race_enc]]
        pred_seconds = model.predict(features)[0]

        minutes = int(pred_seconds // 60)
        seconds = pred_seconds % 60
        prediction = f"{minutes}:{seconds:.3f}"

    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)