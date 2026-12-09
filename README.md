# AI-Based Smart Heat and Dust Control for Urban Systems

An intelligent machine learning-based system designed to monitor, predict, and regulate urban environmental conditions, including temperature, humidity, air quality, and rainfall. The system combines environmental sensors, predictive machine learning models, and automated control mechanisms to support smarter and more sustainable urban environments.

## Overview

Urban areas experience increasing environmental challenges due to rising temperatures, dust pollution, and changing weather conditions. This project introduces a smart environmental monitoring and control system that uses machine learning to analyze environmental parameters and automate suitable responses.

The system collects real-time environmental data through sensors, processes the data using trained machine learning models, and provides monitoring through a Flask-based web dashboard.

## Key Features

- Real-time environmental data collection using ESP32 and environmental sensors.
- Temperature and humidity prediction using Random Forest.
- Air quality classification using machine learning.
- Rainfall prediction using XGBoost.
- Time-series forecasting using LSTM.
- Automated fan and water pump control based on environmental conditions.
- Web-based environmental monitoring dashboard.
- Historical data storage and monitoring using SQLite.

## System Architecture

The system consists of three major components:

**1. Data Acquisition**
- ESP32 microcontroller.
- DHT11 temperature and humidity sensor.
- BMP280 pressure sensor.
- MQ135 and MQ2 gas sensors.
- LDR light sensor.
- Rain sensor.
- Wireless communication using 433 MHz modules.

**2. Machine Learning and Prediction**

Multiple machine learning models are implemented to analyze environmental conditions:

| Model | Application |
|---|---|
| Random Forest | Weather prediction |
| Random Forest | Air quality classification |
| XGBoost | Rainfall prediction |
| LSTM | Temperature and humidity forecasting |

**3. Monitoring and Automated Control**
- Flask-based web dashboard.
- SQLite database for historical records.
- Automated fan activation based on temperature and humidity.
- Automated water pump control based on air-quality sensor readings.

## Technologies Used

- **Programming:** Python
- **Machine Learning:** Random Forest, XGBoost, LSTM
- **Backend:** Flask, PHP
- **Database:** SQLite
- **Hardware:** ESP32, DHT11, BMP280, MQ135, MQ2, LDR, Rain Sensor
- **Frontend:** HTML, CSS, JavaScript
- **Data Processing:** Pandas, NumPy, Scikit-learn

## Dataset

The project uses an environmental dataset named `clima_dataset.csv`.

- Total records: 19,940
- Training records: 13,958
- Calibration records: 1,994
- Testing records: 3,988

Environmental parameters include:
- Temperature
- Humidity
- Light
- Air quality
- Pressure
- Rain sensor readings
- Rainfall detection

## Model Performance

The implemented machine learning models achieved the following results:

| Prediction Task | Model | Accuracy |
|---|---|---:|
| Weather Prediction | Random Forest | 98.80% |
| Air Quality Classification | Random Forest | 93.05% |
| Rainfall Prediction | XGBoost | 99.67% |

### LSTM Forecasting Results

| Parameter | Forecast Horizon | MAE | RMSE |
|---|---:|---:|---:|
| Temperature | 15 | 2.1181 | 3.1784 |
| Temperature | 30 | 2.5539 | 3.8915 |
| Temperature | 60 | 3.5318 | 4.9917 |
| Humidity | 15 | 7.0754 | 9.4782 |
| Humidity | 30 | 8.2232 | 10.9276 |
| Humidity | 60 | 10.1710 | 13.1126 |

## Automated Control Mechanism

The system uses predefined threshold-based control logic:

**Fan Control**
- ON when temperature exceeds 30°C or humidity exceeds 73°C (relative humidity percentage).
- OFF when the activation conditions are no longer met.

**Water Pump Control**
- ON when MQ2 sensor readings exceed 1000.
- OFF when readings fall below 800.
- Maintains the previous state between the thresholds.

## Project Structure

```text
clima/
│
├── app.py
├── dataset.py
├── train.py
├── clima_dataset.csv
├── requirements.txt
│
├── models/
│   └── Trained machine learning models
│
└── templates/
    └── Web dashboard templates
```

## Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/ramya-shree-s/AI-Based-smart-heat-dust-control-for-urban-system.git
```

**2. Navigate to the project directory**

```bash
cd AI-Based-smart-heat-dust-control-for-urban-system
```

**3. Create a virtual environment**

```bash
python -m venv venv
```

**4. Activate the virtual environment**

Windows:

```bash
venv\Scripts\activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Run the application**

```bash
python app.py
```

Open the local Flask URL displayed in your terminal to access the dashboard.

## Project Objectives

- Develop an intelligent environmental monitoring system.
- Apply machine learning techniques for environmental prediction.
- Forecast temperature and humidity using LSTM.
- Implement automated environmental control mechanisms.
- Provide an integrated dashboard for monitoring environmental conditions.

## Future Enhancements

- Integration of advanced air quality forecasting models.
- Improved prediction accuracy using larger real-time datasets.
- Cloud-based environmental data storage.
- Advanced visualization and analytics.
- Expansion to larger urban monitoring networks.

## Conclusion

This project demonstrates the application of machine learning, environmental sensing, predictive analytics, and automated control for smart urban environmental management. By combining predictive models with real-time monitoring and control mechanisms, the system aims to contribute to more efficient and sustainable urban environments.

---

**Developed as a Final Year Project**  
**Department of Artificial Intelligence and Machine Learning**  
**Cambridge Institute of Technology, Bengaluru**
