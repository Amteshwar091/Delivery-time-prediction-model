# Delivery-time-prediction-model

## Project Overview
This project utilizes Machine Learning to predict food delivery times based on geospatial data, delivery agent demographics, and historical performance. It features a custom implementation of the **Haversine formula** for calculating real-world distances and uses a **Random Forest Regressor** for accurate time estimation.

## Key Features
* **Geospatial Feature Engineering:** Calculates geodesic distance between restaurant and customer using raw latitude/longitude data.
* **Data Visualization:** Interactive analysis of correlations (Age vs. Time, Distance vs. Time) using Plotly.
* **Model Persistence:** Saves the trained model using `joblib` for future API deployment.

## Tech Stack
* **Language:** Python
* **Libraries:** Scikit-Learn, Pandas, NumPy, Plotly
* **Model:** Random Forest Regressor

## How to Run
1.  Clone the repository.
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3.  Place the dataset (`FoodDelivery.csv`) in the root folder.
4.  Run the script:
    ```bash
    python delivery_prediction.py
    ```

