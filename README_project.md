# 🚗 BADRI Motor Analytics Suite

A comprehensive **Motor Comprehensive Insurance Analytics** web application built with Streamlit, tailored to BADRI Management Consultancy's motor actuarial services for the KSA market.

---

## 📦 Prerequisites

- Python 3.9 or higher
- pip (Python package manager)

---

## 🛠️ Local Setup & Testing

### Step 1: Create a virtual environment (recommended)

```bash
python -m venv venv

# Activate on Windows:
venv\Scripts\activate

# Activate on macOS/Linux:
source venv/bin/activate
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Place data files

Ensure these two CSV files are in the **same folder** as `app.py`:
- `Premium_Comp_Retail_2024.csv`
- `Claims_Comp_Retail_2024.csv`

### Step 4: Run the app locally

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501` in your browser.

---

## 🚀 Deployment on Streamlit Cloud (Free)

1. Push the project folder to a **GitHub repository**
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → Connect your GitHub repo
4. Set:
   - **Repository:** your-repo-name
   - **Branch:** main
   - **Main file path:** `app.py`
5. Click **Deploy**

> ⚠️ If your CSV files contain sensitive client data, add them to `.gitignore` and use [Streamlit Secrets](https://docs.streamlit.io/streamlit-cloud/get-started/deploy-an-app/connect-to-data-sources/secrets-management) or upload via a file uploader widget instead.

---

## 📱 App Pages

| Page | Description |
|------|-------------|
| 🏠 Executive Dashboard | KPIs, portfolio overview, alerts |
| 📊 Portfolio Analysis | Demographics, vehicle profile, NCD, repair type |
| 📉 Claims Analytics | Frequency, severity, trends, development patterns |
| 💰 Pricing Insights | Rate adequacy, relativities, pricing matrix |
| 🤖 Predictive Models | ML claim probability + pure premium calculator |
| ⚠️ Risk Segmentation | High-risk segments, risk maps, UW recommendations |

---

## 🔧 Customisation Notes

- **Sidebar filters** (Region, Vehicle Type, Repair Type) apply globally to all pages
- **Target Loss Ratio** on the Pricing page is interactive — adjust to match your client's targets
- **Pure Premium Calculator** uses a trained Gradient Boosting model — inputs are real-time
- The **Risk Flag threshold** on the Risk Segmentation page is adjustable via slider

---

## 📁 File Structure

```
badri_motor_app/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── Premium_Comp_Retail_2024.csv    # Premium / policy data
└── Claims_Comp_Retail_2024.csv     # Claims data
```

---

## 🏢 About

Built for **BADRI Management Consultancy** — GCC's leading actuarial consulting firm.  
Aligns with their Motor Actuarial, Business Intelligence, and Portfolio Monitoring services.

Website: [badriconsultancy.com](https://badriconsultancy.com)
