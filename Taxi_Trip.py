import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np

# 1. Membaca file CSV
df = pd.read_csv('taxi_trip_pricing.csv')

# 2. Pembersihan Data (Data Cleaning)
df = df.dropna(subset=['Trip_Distance_km', 'Trip_Price'])

# 3. Analisis Harga Terbesar dan Terkecil
max_price = df['Trip_Price'].max()
min_price = df['Trip_Price'].min()

# Mencari data trip dengan harga tersebut
trip_termahal = df[df['Trip_Price'] == max_price].iloc[0]
trip_termurah = df[df['Trip_Price'] == min_price].iloc[0]

print("=== Analisis Harga Taxi Trip ===")
print(f"Harga Termahal: ${max_price}")
print(f"Detail Trip Termahal: Jarak {trip_termahal['Trip_Distance_km']} km")
print("-" * 30)
print(f"Harga Termurah: ${min_price}")
print(f"Detail Trip Termurah: Jarak {trip_termurah['Trip_Distance_km']} km")
print("=" * 30)

# 4. Visualisasi Data
plt.figure(figsize=(10, 6))
plt.scatter(df['Trip_Distance_km'], df['Trip_Price'], alpha=0.5)
plt.xlabel('Trip Distance (km)')
plt.ylabel('Trip Price')
plt.title('Hubungan antara Jarak Perjalanan dan Harga Taxi')
plt.grid(True)
plt.show()

# 5. Persiapan Data untuk Model Regresi
X = df[['Trip_Distance_km']]
y = df['Trip_Price']

# Bagi data menjadi data latih dan data uji
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Bangun model regresi linier
model = LinearRegression()
model.fit(X_train, y_train)

# Prediksi harga pada data uji
y_pred = model.predict(X_test)

# Evaluasi model
r_squared = model.score(X_test, y_test)
print(f"R-squared (Kekuatan hubungan Jarak vs Harga): {r_squared:.4f}")

# 7. Visualisasi hasil prediksi
plt.figure(figsize=(10, 6))
plt.scatter(X_test, y_test, label='Data Asli (Test)', alpha=0.5)
plt.plot(X_test, y_pred, color='red', label='Garis Regresi (Prediksi)')
plt.xlabel('Trip Distance (km)')
plt.ylabel('Trip Price')
plt.title('Prediksi Harga Taxi berdasarkan Jarak Perjalanan')
plt.legend()
plt.grid(True)
plt.show()

# 8. Gunakan model untuk prediksi baru
distance_to_predict = [[5], [10]]
predicted_prices = model.predict(distance_to_predict)

print("=== Prediksi Harga Baru ===")
print(f"Perkiraan harga untuk jarak 5 km: ${predicted_prices[0]:.2f}")
print(f"Perkiraan harga untuk jarak 10 km: ${predicted_prices[1]:.2f}")
