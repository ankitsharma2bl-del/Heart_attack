from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load("heart_attack (1).joblib")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        inputs = [
            float(request.form['HighBP']),
            float(request.form['HighChol']),
            float(request.form['CholCheck']),
            float(request.form['BMI']),
            float(request.form['Smoker']),
            float(request.form['Stroke']),
            float(request.form['Diabetes']),
            float(request.form['PhysActivity']),
            float(request.form['HvyAlcoholConsump']),
            float(request.form['MentHlth']),
            float(request.form['PhysHlth']),
            float(request.form['Sex']),
            float(request.form['Age'])
        ]

        input_array = np.array([inputs])
        output = model.predict(input_array)[0]

        if output == 1:
            result = "⚠️ High Chance of Heart Disease"
        else:
            result = "✔️ Low Chance of Heart Disease"

        return render_template('index.html', result=result)

    except:
        return "Input error! Please fill all fields."

if __name__ == "__main__":
    app.run(debug=True)
