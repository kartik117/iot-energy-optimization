# AI-Driven IoT System for Intelligent Energy Optimization in Residential Buildings

**CIS 600 — Internet of Things: Application Development**
**Spring 2026 · Syracuse University**

An end-to-end AI-driven IoT system that combines a realistic smart-home simulator, AWS cloud pipeline, machine learning forecasting, rule-based optimization, and Q-learning reinforcement learning to reduce residential energy cost and peak demand in cold-climate conditions.

---

## Team

| Name | Email |
|------|-------|
| Kartik Mahesh Bamble | kbamble@syr.edu |
| Aditya Vinod Shelke  | avshelke@syr.edu |
| Parth Sojitra        | psojitra@syr.edu |
| Yash Vinayak Jadhav  | yjadhav@syr.edu |

**Instructor:** Priyantha Kumarawadu, PhD

---

## Headline Results

| Metric | Value |
|--------|-------|
| Telemetry records collected | **123,483** over 30 days |
| ML records sampled for training | 5,000 (seed=42) |
| Best forecasting model | **Linear Regression** (MAE=0.85 kW, R²=0.63) |
| Rule-based cost reduction | **10.25%** |
| Rule-based peak power reduction | **13.93%** |
| Comfort violations added by optimization | **0** |
| RL agent cost reduction | 1.71% (underperforms rule-based by 8.5pp) |

Our headline research contribution is an honest three-way trade-off analysis showing that well-engineered domain heuristics outperform data-hungry RL under limited single-home data conditions.

---

## Project Structure

```
iot-energy-project/
├── README.md                         ← You are here
├── paper/
│   ├── CIS600_IEEE_Paper.docx        ← IEEE 2-column paper (7 pages)
│   └── CIS600_IEEE_Paper.pdf         ← PDF preview
├── presentation/
│   ├── CIS600_Presentation.pptx      ← 12 main + 2 backup slides
│   └── CIS600_Presentation.pdf
├── notebooks/
│   └── CIS600_Project_Notebook.ipynb ← Pre-executed results notebook
├── src/
│   ├── 01b_download_sample_from_s3.py
│   ├── 02_consolidate_to_dataframe.py
│   ├── 03_exploratory_data_analysis.py
│   ├── 04_feature_engineering.py
│   ├── 05_train_forecasting_models.py
│   ├── 06_optimization_engine.py
│   ├── 08_rl_optimization_engine.py
│   ├── 09_make_table_images.py
│   ├── 10_build_paper.py
│   └── 11_make_simulator_visuals.py
├── simulator/
│   ├── winter_simulator_v2.py        ← Main simulator (473 LOC)
│   ├── config.py                      ← Tariffs, device ranges, coords
│   ├── test_mqtt.py                   ← Quick MQTT connectivity test
│   └── certs/
│       ├── AmazonRootCA1.pem          ← Public Amazon root cert
│       ├── AmazonRootCA3.pem          ← Public Amazon root cert
│       └── README.txt                 ← Security notes
├── dashboard/
│   └── app.py                         ← 7-tab Streamlit dashboard
├── screenshots/                       ← 18 pre-generated PNG figures
│   └── fig_*.png
└── data/
    └── processed/                     ← CSV outputs from pipeline
        ├── telemetry_consolidated.csv
        ├── telemetry_features.csv
        ├── model_metrics.csv
        ├── optimization_summary.csv
        └── rl_optimization_summary.csv
```

---

## Quick Start

### Requirements

- Python 3.12+
- AWS account (optional — only if re-running data collection)

### Setup

```bash
# Clone or extract the project
cd iot-energy-project

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows PowerShell

# Install dependencies
pip install pandas numpy scikit-learn statsmodels matplotlib seaborn plotly streamlit python-docx AWSIoTPythonSDK requests
```

### Option A — Review results (fastest, no execution needed)

1. **Open the notebook** for a complete walkthrough with all outputs pre-embedded:
   ```
   notebooks/CIS600_Project_Notebook.ipynb
   ```
   Every code cell already has its output (tables, charts, metrics) visible — no need to run anything.

2. **Read the IEEE paper:**
   ```
   paper/CIS600_IEEE_Paper.docx
   ```

3. **Review the presentation:**
   ```
   presentation/CIS600_Presentation.pptx
   ```

### Option B — Run the interactive dashboard

```bash
streamlit run dashboard/app.py
```

Opens a 7-tab dashboard at `http://localhost:8501`:
- **Tab 1** — Live Telemetry
- **Tab 2** — Feature Engineering
- **Tab 3** — ML Forecasting
- **Tab 4** — Rule-Based Optimization
- **Tab 5** — Reinforcement Learning
- **Tab 6** — RL vs. Heuristic (Trade-off)
- **Tab 7** — Architecture & Security

### Option C — Re-run the full pipeline

```bash
# (Optional) Download fresh telemetry sample from S3
#   Requires AWS credentials configured via `aws configure`
python src/01b_download_sample_from_s3.py

# Consolidate JSON -> DataFrame
python src/02_consolidate_to_dataframe.py

# EDA plots
python src/03_exploratory_data_analysis.py

# Feature engineering
python src/04_feature_engineering.py

# Train ML forecasting models
python src/05_train_forecasting_models.py

# Rule-based optimization
python src/06_optimization_engine.py

# Q-learning RL agent (~5 minutes)
python src/08_rl_optimization_engine.py

# Generate publication-ready table images
python src/09_make_table_images.py

# Generate simulator architecture visuals
python src/11_make_simulator_visuals.py

# Rebuild the IEEE paper (.docx)
python src/10_build_paper.py
```

### Option D — Run the simulator against AWS IoT Core

Requires a configured AWS IoT Thing with X.509 certificate. Place `device.pem.crt` and `private.pem.key` in `simulator/certs/`, then:

```bash
cd simulator
python test_mqtt.py          # Verify connectivity first
python winter_simulator_v2.py # Start publishing telemetry
```

See `simulator/certs/README.txt` for certificate setup details.

---

## System Architecture

Three-tier IoT reference design:

1. **Device Tier** — Python simulator (`winter_simulator_v2.py`) emulates 14 residential appliances with realistic physical dynamics (thermostat hysteresis, compressor cycling, laundry/kitchen events, sensor noise). Integrates with Open-Meteo API for live Syracuse outdoor temperatures.

2. **Network & Cloud Tier** — MQTT over TLS 1.2 to AWS IoT Core. X.509 mutual authentication. IoT Rule routes messages to Amazon S3 as JSON objects.

3. **Analytics Tier** — pandas/scikit-learn ML pipeline, NumPy Q-learning RL agent, Streamlit dashboard for visualization.

---

## Key Research Findings

### 1. Linear Regression > Ensembles for IoT Forecasting
With 5,000 irregularly-sampled records and 44 engineered features, Linear Regression (R²=0.63) matched or outperformed Random Forest and Gradient Boosting. Careful feature engineering trumped model complexity.

### 2. Rule-Based Optimization Delivers Substantial Savings
Three simple strategies (load shifting, thermostat setback, pre-heating) reduced cost by 10.25% and peak power by 13.93% without any new comfort violations.

### 3. RL Underperforms Heuristics under Limited-Data Conditions
The Q-learning agent autonomously discovered useful actions (preheat 37%, shift_laundry 17.8%) but achieved only 1.71% cost reduction — 8.5 percentage points below the rule-based optimizer. Three factors explain this gap:
- State-space undersampling (only 104 of 216 states visited)
- Comfort penalty dominating the reward signal
- Deterministic replay training limiting exploration

This is a publishable finding: for single-home residential optimization with limited data, well-engineered heuristics can outperform data-hungry RL. We expect the gap to reverse with Deep Q-Networks, richer rewards, and federated multi-home datasets.

---

## Security Notes

**Important:** The private X.509 certificate (`device.pem.crt`) and private key (`private.pem.key`) required to connect the simulator to our AWS IoT Core endpoint are **intentionally excluded** from this submission.

Only the public Amazon Root CAs are included. This follows the principle of least privilege and prevents unauthorized use of our AWS account.

To reproduce the data collection pipeline, a grader must:
1. Create their own AWS IoT Thing
2. Generate an X.509 certificate with policy scoped to `home/energy/telemetry`
3. Place the downloaded `.crt` and `.key` files in `simulator/certs/`
4. Update paths in `simulator/config.py` if needed

See `simulator/certs/README.txt` for full details.

---

## Deliverables Map

This project satisfies all CIS 600 final project requirements:

| Requirement | Location |
|-------------|----------|
| Final Project Report (IEEE 2-column) | `paper/CIS600_IEEE_Paper.docx` |
| Source Code / Simulation files | `src/*.py` + `simulator/*.py` + `dashboard/*.py` |
| Python notebook (.ipynb) with outputs | `notebooks/CIS600_Project_Notebook.ipynb` |
| PowerPoint slide deck | `presentation/CIS600_Presentation.pptx` |

---

## References

The paper cites 10 peer-reviewed sources covering smart-home IoT systems, ML forecasting, intelligent HVAC control, deep RL for building energy, and AWS IoT Core developer guidance. See the IEEE paper Section IX for full bibliography.

---

*Last updated: April 2026 · CIS 600 · Spring 2026 · Syracuse University*
