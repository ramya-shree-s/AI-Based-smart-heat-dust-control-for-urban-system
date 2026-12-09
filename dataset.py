
import numpy as np
import pandas as pd

np.random.seed(42)

N = 20000
t = np.arange(N)

# Environmental sensor readings
temperature = 26 + 3*np.sin(2*np.pi*t/1440) + np.random.normal(0, 0.3, N)
humidity = 60 - 5*np.sin(2*np.pi*t/1440) + np.random.normal(0, 1, N)
light = np.clip(2200 + 1700*np.sin(2*np.pi*t/1440) + np.random.normal(0, 100, N), 0, 4095)
air = np.clip(600 + 120*np.sin(2*np.pi*t/300) + np.random.normal(0, 50, N), 100, 3500)
pressure = 1013 + 2*np.sin(2*np.pi*t/720) + np.random.normal(0, 0.5, N)

# Rain sensor: dry = 4095, detected rain = 2391–2544
rain_sensor = np.full(N, 4095.0)
rain_detected = np.zeros(N, dtype=int)
rain_warning = np.zeros(N, dtype=int)

# Simulated rain events
starts = np.sort(np.random.choice(np.arange(10, N-10, 20), 56, replace=False))

for s in starts:
    rain_sensor[s-5:s] = np.linspace(3100, 2600, 5)
    rain_sensor[s:s+5] = np.random.uniform(2391, 2544, 5)
    rain_detected[s:s+5] = 1
    rain_warning[s-5:s] = 1

# Weather and air quality classifications
weather = np.where(temperature > 27, "HOT",
          np.where(temperature < 20, "COOL",
          np.where((humidity >= 70) & (light >= 2000), "CLOUDY", "NORMAL")))

air_quality = np.where(air <= 500, "GOOD",
              np.where(air <= 2500, "MODERATE", "BAD"))

# One-minute future prediction targets
df = pd.DataFrame({
    "Timestamp": pd.date_range(
        end=pd.Timestamp.now().floor("min"),
        periods=N, freq="min"
    ),
    "Temperature": temperature,
    "Humidity": humidity,
    "Light": light,
    "Air": air,
    "Pressure": pressure,
    "Rain_Sensor": rain_sensor,
    "Rain_Detected": rain_detected,
    "Weather": weather,
    "Air_Quality": air_quality,
    "Rain_Within_5_Min": rain_warning,
})

for minutes in (15, 30, 60):
    df[f"Temperature_{minutes}_Min"] = df["Temperature"].shift(-minutes)
    df[f"Humidity_{minutes}_Min"] = df["Humidity"].shift(-minutes)

# Remove rows without future targets
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)

df.to_csv("clima_dataset.csv", index=False)

print("Dataset saved: clima_dataset.csv")
print("Total rows:", len(df))
print("Total columns:", len(df.columns))
print("Moisture included:", "Moisture" in df.columns)
print(df.head())
