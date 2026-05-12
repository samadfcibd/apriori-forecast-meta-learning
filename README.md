# Forecast Meta-Learning (A-priori Pipeline Selection)

This project implements an **A-priori meta-learning approach** to predict the impact of data and preprocessing choices on forecasting performance **before model training**.

## 🎯 Objective

Estimate ΔRMSE improvement from:
- Adding new data sources (e.g. social, weather)
- Applying preprocessing steps (lags, scaling, etc.)

## 📊 Scenarios

1. Pokémon price forecasting  
2. Electricity generation forecasting  

## 🧠 Approach

1. Generate pipeline configurations  
2. Train forecasting models  
3. Store performance + meta-features  
4. Train meta-model (XGBoost)  
5. Predict improvement for new data  

---

## ⚙️ Setup

```bash
chmod +x setup.sh
./setup.sh