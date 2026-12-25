"""Input preparation for the saved car-price pipeline."""
import pandas as pd


def prepare_input(data, metadata):
    """Convert one user entry to the feature schema used during training."""
    year = int(data["year"])
    reference_year = int(metadata["current_year"])
    if year > reference_year or year < 1900:
        raise ValueError(f"Model year must be between 1900 and {reference_year}.")
    km = float(data["km_driven"])
    if km < 0:
        raise ValueError("Kilometres driven must be non-negative.")
    brand = data["brand"]
    if brand in metadata["rare_brands"] or brand not in metadata["brands"]:
        brand = "Other"
    row = {
        "car_age": reference_year - year,
        "km_driven": km,
        "brand": brand,
        "fuel": data["fuel"],
        "seller_type": data["seller_type"],
        "transmission": data["transmission"],
        "owner": data["owner"],
    }
    return pd.DataFrame([row], columns=metadata["num_cols"] + metadata["cat_cols"])
