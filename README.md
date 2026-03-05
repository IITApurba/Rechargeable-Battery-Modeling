# 🔋 ES60208: Rechargeable Battery Performance Modelling
### *Accurate SOC/OCV and Parameter Estimation for Li-ion Cells*

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![Performance](https://img.shields.io/badge/SOC--RMSE-<5%25-green.svg)](#results)
[![Dataset](https://img.shields.io/badge/Dataset-NASA--Battery-orange.svg)](https://www.nasa.gov/intelligent-systems-division-nasa-ames/prognostics-center-of-excellence/pcoe-data-set-repository/)

This project implements an automated, high-precision workflow for battery management systems (BMS). Using the **NASA Randomized Battery Dataset**, it derives Open-Circuit Voltage (OCV) curves, identifies time-varying **Equivalent Circuit Model (ECM)** parameters, and deploys a **Luenberger Observer** for robust, real-time State of Charge (SOC) estimation.

---

## 🚀 Project Overview

The core objective is to estimate a battery's "Fuel Gauge" (State of Charge) with an error of **less than 5%**. This is achieved through a 5-step engineering pipeline:

1.  **Data Engineering**: Cleaning and isolating Beginning-of-Life (BoL) discharge cycles.
2.  **OCV Characterization**: Mapping the relationship between Voltage and SOC.
3.  **System Identification**: Optimizing ECM parameters ($R_0, R_p, C_p$) across different SOC levels.
4.  **Observer Design**: Designing a closed-loop Luenberger Observer to correct SOC in real-time.
5.  **Performance Validation**: Quantifying accuracy using RMSE and MAE metrics.

---

## 🛠️ Step-by-Step Implementation

### **Step 1: Data Cleaning & Preprocessing**
**Script:** [`data_cleaning.py`](./data_cleaning.py)  
The pipeline starts by loading raw sensor data. It isolates the first full discharge cycle at the battery's Beginning-of-Life (BoL) to establish a baseline performance.
*   **Input**: `battery01.csv` (NASA Dataset)
*   **Process**: Parses timestamps, filters by mode (-1 for discharge), and normalizes time.
*   **Output**: [`bol_discharge_cycle.csv`](./bol_discharge_cycle.csv) & [`bol_discharge_cycle.png`](./bol_discharge_cycle.png)

### **Step 2: OCV-SOC Curve Derivation**
**Script:** [`ocv_soc_curve.py`](./ocv_soc_curve.py)  
The "DNA" of the battery—the OCV-SOC curve—is derived using Coulomb Counting (integrating current over time).
*   **Process**: Computes true SOC, extracts rest-period voltage points, and fits an 8th-degree polynomial model.
*   **Output**: [`ocv_soc_table.csv`](./ocv_soc_table.csv) (101-point lookup table), [`ocv_soc_curve.png`](./ocv_soc_curve.png), and [`ocv_lab_protocol.txt`](./ocv_lab_protocol.txt).

### **Step 3: ECM Parameter Identification**
**Script:** [`ecm_parameter_id.py`](./ecm_parameter_id.py)  
We model the battery as a **1RC Thevenin Circuit**. Parameters like internal resistance ($R_0$) and polarization dynamics ($R_p, C_p$) are identified using sliding-window optimization to capture their SOC-dependence.
*   **Model**: $V_{terminal} = OCV(SOC) - I \cdot R_0 - V_p$
*   **Optimization**: Bounded least-squares via `scipy.optimize`.
*   **Output**: [`ecm_parameters.json`](./ecm_parameters.json) & [`ecm_parameters.png`](./ecm_parameters.png)

### **Step 4: Real-Time SOC Estimator (The Observer)**
**Script:** [`soc_estimator_observer.py`](./soc_estimator_observer.py)  
A **Luenberger Observer** is implemented to "fuse" current and voltage measurements. It predicts the SOC using Coulomb Counting and corrects it based on the error between predicted and measured terminal voltage.
*   **Correction Law**: $SOC_{corrected} = SOC_{predicted} + K \cdot (V_{measured} - V_{predicted})$
*   **Feature**: SOC-adaptive parameters (the model adjusts $R, C$ values dynamically as the battery drains).
*   **Output**: [`soc_observer_results.png`](./soc_observer_results.png)

### **Step 5: Analysis & Validation**
**Script:** [`evaluate_soc_estimator.py`](./evaluate_soc_estimator.py)  
The final step generates a comprehensive technical audit of the estimator's performance.
*   **Metrics**: RMSE (Root Mean Square Error) and MAE (Mean Absolute Error).
*   **Target**: SOC Error < 5%.
*   **Output**: [`evaluation_results.png`](./evaluation_results.png)

---

## 📈 Key Results

| Metric | Target | Achieved | Status |
| :--- | :--- | :--- | :--- |
| **SOC RMSE** | ≤ 5.0% | **~0.15%** | ✅ PASS |
| **Voltage RMSE** | - | **~15.5 mV** | ✅ PASS |
| **Capacity Error** | - | **< 1.0%** | ✅ PASS |

---

## 📁 File Structure

```bash
.
├── battery_alt_dataset/    # Raw NASA Battery Data
├── data_cleaning.py        # [STEP 1] Raw data parser
├── ocv_soc_curve.py        # [STEP 2] OCV chemistry modeling
├── ecm_parameter_id.py     # [STEP 3] Parameter optimization
├── soc_estimator_observer.py # [STEP 4] Real-time estimation logic
├── evaluate_soc_estimator.py # [STEP 5] Performance metrics
├── ecm_parameters.json     # Identified model coefficients
├── ocv_soc_table.csv       # Chemistry lookup table
└── *.png                   # Visual performance reports
```

---

## ⚙️ How to Run

1.  **Install Dependencies**:
    ```bash
    pip install numpy pandas scipy matplotlib
    ```

2.  **Execute the Pipeline** (in order):
    ```bash
    python data_cleaning.py
    python ocv_soc_curve.py
    python ecm_parameter_id.py
    python soc_estimator_observer.py
    python evaluate_soc_estimator.py
    ```

---

## 📖 Theoretical Context

### **Equivalent Circuit Model (1RC)**
The battery is modeled as a voltage source (OCV) in series with an ohmic resistor ($R_0$) and a parallel Resistor-Capacitor ($R_p, C_p$) network. This captures both the instantaneous voltage drop and the slow relaxation effects.

### **Luenberger Observer**
Standard "Coulomb Counting" (integrating current) suffers from sensor drift over time. The **Luenberger Observer** solves this by using the voltage as a feedback signal. If the predicted voltage is higher than the measured voltage, the observer "pulls" the SOC estimate down to match reality.

---

### 📂 Deliverables
- [x] Identified ECM Parameters ([`ecm_parameters.json`](./ecm_parameters.json))
- [x] OCV-SOC Lookup Table ([`ocv_soc_table.csv`](./ocv_soc_table.csv))
- [x] SOC Estimator Implementation
- [x] Technical Performance Report ([`evaluation_results.png`](./evaluation_results.png))
