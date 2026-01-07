import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# 1. Load dataset
df = pd.read_csv('taxi_trip_pricing.csv')

# 2. Data Cleaning
df = df.dropna(subset=['Trip_Distance_km', 'Trip_Price'])

# 3. Analisis harga tertinggi dan terendah
max_price = df['Trip_Price'].max()
min_price = df['Trip_Price'].min()

trip_termahal = df[df['Trip_Price'] == max_price].iloc[0]
trip_termurah = df[df['Trip_Price'] == min_price].iloc[0]

print("=== Analisis Harga Taxi Trip ===")
print(f"Harga Termahal: ${max_price}")
print(f"Jarak: {trip_termahal['Trip_Distance_km']} km")
print(f"Harga Termurah: ${min_price}")
print(f"Jarak: {trip_termurah['Trip_Distance_km']} km")

# 4. Visualisasi hubungan jarak dan harga
plt.scatter(df['Trip_Distance_km'], df['Trip_Price'], alpha=0.5)
plt.xlabel('Trip Distance (km)')
plt.ylabel('Trip Price')
plt.title('Hubungan Jarak dan Harga Taxi')
plt.grid(True)
plt.show()

# 5. Persiapan data
X = df[['Trip_Distance_km']]
y = df['Trip_Price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Model Regresi Linier
model_lr = LinearRegression()
model_lr.fit(X_train, y_train)

# 7. Evaluasi
r_squared = model_lr.score(X_test, y_test)
print(f"R-squared: {r_squared:.4f}")

# 8. Prediksi data baru
distance_to_predict = [[5], [10]]
predicted_prices = model_lr.predict(distance_to_predict)

print("Prediksi Harga:")
print(f"5 km : ${predicted_prices[0]:.2f}")
print(f"10 km: ${predicted_prices[1]:.2f}")
