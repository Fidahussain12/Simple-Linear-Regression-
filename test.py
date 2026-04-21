import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Data
data = {
    'FUELCONSUMPTION_COMB': [7.2, 8.1, 9.5, 10.5, 12.0, 7.8, 9.0, 13.5, 6.9, 11.0],
    'CO2EMISSIONS': [120, 140, 165, 185, 220, 130, 160, 250, 115, 195]
}

df = pd.DataFrame(data)

# X aur Y
X = df[['FUELCONSUMPTION_COMB']]
Y = df['CO2EMISSIONS']

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Model train
model = LinearRegression()
model.fit(X_train, Y_train)

# Predict
Y_pred = model.predict(X_test)

# Results
print("=== Simple Linear Regression Results ===")
print(f"Slope (m): {model.coef_[0]:.2f}")
print(f"Intercept (c): {model.intercept_:.2f}")
print(f"\nFormula: CO2 = {model.coef_[0]:.2f} × Fuel + {model.intercept_:.2f}")
print("\n--- Actual vs Predicted ---")
for i in range(len(X_test)):
    print(f"Fuel: {X_test.iloc[i,0]:.1f}L → Actual: {Y_test.iloc[i]}g, Predicted: {Y_pred[i]:.1f}g")

# Graph
plt.scatter(X_test, Y_test, color='blue', label='Actual', s=100)
plt.scatter(X_test, Y_pred, color='red', label='Predicted', s=100)
plt.plot(X_test, Y_pred, color='green', linewidth=2, label='Regression Line')
plt.xlabel("Fuel Consumption (L/100km)")
plt.ylabel("CO2 Emission (g/km)")
plt.title("Simple Linear Regression")
plt.legend()
plt.savefig('linear_regression_result.png')
print("\n✅ Graph save ho gaya: linear_regression_result.png")