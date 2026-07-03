from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load trained pipeline
model = pickle.load(open("model.pkl", "rb"))

@app.route('/')
def home():
    return render_template("forms.html")

@app.route('/predict', methods=['POST'])
def predict():

    Area = request.form['Area']
    Item = request.form['Item']
    Year = int(request.form['Year'])
    Rainfall = float(request.form['Rainfall'])
    Pesticides = float(request.form['Pesticides'])
    Temperature = float(request.form['Temperature'])

    data = pd.DataFrame({
        'Area':[Area],
        'Item':[Item],
        'Year':[Year],
        'average_rain_fall_mm_per_year':[Rainfall],
        'pesticides_tonnes':[Pesticides],
        'avg_temp':[Temperature]
    })

    prediction = model.predict(data)

    return render_template("forms.html",
        prediction_text="Predicted Yield : {:.2f} hg/ha".format(prediction[0])
    )

if __name__=="__main__":
    app.run(debug=True)