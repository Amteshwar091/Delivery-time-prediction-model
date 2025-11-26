
import pandas as pd
import numpy as np
import plotly.express as px
import joblib

data = pd.read_csv("/content/drive/MyDrive/FoodDelivery.csv", encoding='latin1')
print(data.head())

data.info()
print("\nMissing values:\n", data.isnull().sum())
data = data.dropna()

R = 6371 

def deg_to_rad(degrees):
    return degrees * (np.pi / 180)

def distcalculate(lat1, lon1, lat2, lon2):
    d_lat = deg_to_rad(lat2 - lat1)
    d_lon = deg_to_rad(lon2 - lon1)
    a = np.sin(d_lat / 2) ** 2 + np.cos(deg_to_rad(lat1)) * np.cos(deg_to_rad(lat2)) * np.sin(d_lon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c

data['distance'] = data.apply(lambda row: distcalculate(
    row['Restaurant_latitude'],
    row['Restaurant_longitude'],
    row['Delivery_location_latitude'],
    row['Delivery_location_longitude']
), axis=1)

print("\nData with calculated distances:\n", data.head())

figure = px.scatter(
    data_frame=data,
    x="distance",
    y="Time_taken(min)",
    size="Time_taken(min)",
    trendline="ols",
    title="Relationship Between Distance and Time Taken"
)
figure.show()

figure = px.scatter(
    data_frame=data,
    x="Delivery_person_Age",
    y="Time_taken(min)",
    size="Time_taken(min)",
    color="distance",
    trendline="ols",
    title="Relationship Between Time Taken and Age"
)
figure.show()

figure = px.scatter(
    data_frame=data,
    x="Delivery_person_Ratings",
    y="Time_taken(min)",
    size="Time_taken(min)",
    color="distance",
    trendline="ols",
    title="Relationship Between Time Taken and Ratings"
)
figure.show()

fig = px.box(data,
             x="Type_of_vehicle",
             y="Time_taken(min)",
             color="Type_of_order",
             title="Time Taken vs Vehicle Type and Order Type")
fig.show()

from sklearn.model_selection import train_test_split

X = data[["Delivery_person_Age", "Delivery_person_Ratings", "distance"]]
y = data["Time_taken(min)"]

xtrain, xtest, ytrain, ytest = train_test_split(X, y, test_size=0.1, random_state=42)

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(xtrain, ytrain)

y_pred = model.predict(xtest)

print("\nModel Performance:")
print("Mean Absolute Error:", mean_absolute_error(ytest, y_pred))
print("Mean Squared Error:", mean_squared_error(ytest, y_pred))
print("R² Score:", r2_score(ytest, y_pred))


joblib.dump(model, "delivery_time_prediction_rf.pkl")
print("\n✅ Random Forest model saved successfully as 'delivery_time_prediction_rf.pkl'")

print("\n📦 Food Delivery Time Prediction")
a = int(input("Age of Delivery Partner: "))
b = float(input("Ratings of Previous Deliveries: "))
c = float(input("Total Distance (in km): "))

features = pd.DataFrame([[a, b, c]], columns=["Delivery_person_Age", "Delivery_person_Ratings", "distance"])
predicted_time = model.predict(features)[0]

print(f"Predicted Delivery Time = {predicted_time:.2f} minutes")