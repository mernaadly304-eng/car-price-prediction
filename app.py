import streamlit as st

from model.predict import inference, load_artifacts

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗")
st.title("🚗 Car Price Predictor")
st.write("Estimate a used car's selling price in Indian rupees (INR).")


@st.cache_resource
def get_artifacts():
    return load_artifacts()


try:
    artifacts = get_artifacts()
except Exception as exc:
    st.error(f"Could not load the trained model: {exc}")
    st.stop()

_, metadata = artifacts
with st.form("car_details"):
    brand = st.selectbox("Brand", metadata["brands"])
    year = st.number_input(
        "Model year", min_value=1900, max_value=int(metadata["current_year"]),
        value=2018, step=1,
    )
    km = st.number_input("Kilometres driven", min_value=0, value=60000, step=1000)
    fuel = st.selectbox("Fuel type", metadata["fuels"])
    seller = st.selectbox("Seller type", metadata["seller_types"])
    transmission = st.selectbox("Transmission", metadata["transmissions"])
    owner = st.selectbox("Ownership", metadata["owners"])
    submitted = st.form_submit_button("Estimate price")

if submitted:
    try:
        price = inference({
            "brand": brand, "year": year, "km_driven": km, "fuel": fuel,
            "seller_type": seller, "transmission": transmission, "owner": owner,
        }, artifacts)
        st.metric("Estimated selling price", f"₹{price:,.0f}")
        st.caption("This is a model estimate based on historical data. Actual prices may vary.")
    except (ValueError, KeyError, OverflowError) as exc:
        st.error(f"Could not estimate the price: {exc}")

with st.expander("About the estimate"):
    st.write(
        "The model uses brand, model year, distance driven, fuel, seller type, "
        "transmission and ownership. It was trained on log-transformed prices. "
        f"The training reference year is {metadata['current_year']}."
    )
