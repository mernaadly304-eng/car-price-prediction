# Car Price Prediction

A machine learning project for estimating the selling price of a used car in Indian rupees (INR). The repository includes an exploratory Jupyter notebook, a trained XGBoost regression pipeline and a Streamlit interface.

## Demo

The Streamlit app can be run locally using the commands below. A public demo URL can be added here after deployment to Streamlit Community Cloud.

## Dataset

The local [cars.csv](data/cars.csv) contains used-car records with vehicle name, year, selling price, kilometres driven, fuel, seller type, transmission and ownership. The records match the commonly used CarDekho used-car dataset. Prices are in INR.

## Approach

- Explore the data and derive brand and car age in `carNotebook.ipynb`.
- Compare linear regression, random forest and XGBoost using a train/test split and cross-validation.
- Tune XGBoost with randomized search. The saved pipeline scales numeric features, encodes categories and predicts log-transformed prices.
- Convert predictions back to INR using `expm1`. The age feature uses the training reference year stored in `model/metadata.pkl`.

## Run locally

Use Python 3.11 and run these commands from the repository root.

```bash
git clone https://github.com/mernaadly304-eng/car-price-prediction.git
cd car-price-prediction
python -m venv .venv
```

Activate the environment.

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux use `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. Choose the car details and select **Estimate price**.

## Project files

```text
app.py                       Streamlit interface
carNotebook.ipynb             Analysis, training and evaluation
data/cars.csv                 Dataset
model/preprocess.py           Input feature preparation
model/predict.py              Model loading and inference
model/car_price_pipeline.pkl  Trained pipeline
model/metadata.pkl            Input options and training metadata
requirements.txt              App dependencies
```

## Streamlit Community Cloud

Create an app at [Streamlit Community Cloud](https://share.streamlit.io/), select this repository and the `main` branch, and set the entry point to `app.py`. Select Python 3.11 in advanced settings. After deployment, add the public app URL to the Demo section above.

The estimate reflects the historical training data and may differ from current market prices. Only load the included model files if you trust their source.
