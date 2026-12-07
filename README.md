<div align="center">

# 🏥 MediScope · Hospital Inpatient Discharges Dashboard

**Which diagnoses keep patients longest? What drives the bill? Where does length of stay differ?**
An interactive Streamlit dashboard built on **2,101,588 real New York State hospital stays** (SPARCS 2021).

[![Open the live app](https://img.shields.io/badge/OPEN%20THE%20LIVE%20APP-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://mediscope-nexus.streamlit.app/)

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-groupby%20%2B%20pivot__table-150458?logo=pandas&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-interactive%20charts-3F4F75?logo=plotly&logoColor=white)
![Data](https://img.shields.io/badge/Data-NY%20SPARCS%202021-0B7285)

### 🔗 Live app: **https://mediscope-nexus.streamlit.app/**

[![MediScope login page](screenshots/01-login.png)](screenshots/01-login.png)

</div>

---

| | |
|---|---|
| **Student** | Tanmay Kunal Thakur |
| **Candidate registration number** | 1000389 |
| **School** | Viraj International School |
| **Assessment** | SA-1 Summative Assessment, Scenario 2 · CRS: Artificial Intelligence · Mathematics for AI-II |

## ⚡ Try it in 60 seconds

1. Open **https://mediscope-nexus.streamlit.app/**
   *(free Streamlit apps go to sleep when nobody visits. If you see a sleeping screen, click **"Yes, get this app back up!"** and wait about a minute.)*
2. Click **Continue as Guest** (or sign in with the demo account `demo` / `demo123`).
3. Change a filter in the sidebar. Every KPI card, chart and written insight recalculates.
4. Hover over any chart, then open its **View chart data** table.
5. Visit the other three tabs: **EDA & Insights**, **Data Cleaning** and **Problem & Research**.

## 1. 📌 Project overview: what the dashboard analyses

MediScope is a fictional health-analytics company working with hospitals. Its dashboard helps three kinds of users:

| User | Decision they make | What they look at |
|---|---|---|
| **Hospital administrators** | Bed capacity, staffing and budgets | Length of stay by diagnosis, county and facility; total charges by age group |
| **Clinicians** | Which cases need early discharge planning | Stay and cost by severity of illness and diagnosis |
| **Operations / finance managers** | Payer mix and billing | Distribution and average charges by payment type |

**Data.** New York State SPARCS *Hospital Inpatient Discharges, 2021*: 2,101,588 stays and 33 columns (demographics, diagnosis codes, severity of illness, payer, length of stay, charges and costs).
The original file is about 794 MB, too big for GitHub and for Streamlit Cloud's free tier, so this repository holds a **reproducible 5 % random sample** (about 105,000 rows, fixed seed). See [`scripts/make_sample.py`](scripts/make_sample.py).

### The five research questions

| # | Research question | Answered by |
|---|---|---|
| 1 | Which diagnosis codes are linked to long stays? | **Chart 1**, bar chart |
| 2 | Which age groups incur the highest charges? | EDA tab, age × gender chart |
| 3 | How does patient severity affect total cost? | **Chart 2**, box plot |
| 4 | Are there counties with longer average stays? | **Chart 3**, heatmap |
| 5 | How do different payment types affect the final billing? | **Chart 4**, pie + bar |

The **EDA & Insights** tab writes a plain-English answer to each question, and the answers **update live with the sidebar filters**.

## 2. ✨ Key features

| | Feature |
|---|---|
| 🔐 | **Login screen** with a demo account and a one-click guest mode, plus a **Dark/Light Mode switch** that restyles the whole dashboard |
| 🎛️ | **Sidebar filters:** region, county, age group, gender, severity, payer, admission type, length-of-stay range and an outlier switch. KPIs, charts and insights all react. |
| 📊 | **Five required interactive Plotly charts** (hover, zoom, pan, download as PNG), each with a *View chart data* table |
| 🔍 | **EDA & Insights:** statistical summary (mean, 95 % CI, median, SD, IQR, skewness), Spearman correlation, `groupby` and `pivot_table` analyses |
| 🧹 | **Data Cleaning log:** every cleaning step with row counts, a missing-values chart, engineered columns and a data preview |
| 📖 | **Problem & Research:** users, decisions, research questions, background research and honest limits of the analysis |
| 🧠 | **Careful statistics:** log scales for skewed money data, medians next to means, and heatmap cells built from fewer than 5 discharges left blank |

## 3. 🖼️ Screenshots

> Click any image to open it full size.

### Dashboard: KPIs, bar chart and box plot
[![Dashboard overview](screenshots/02-dashboard-overview.png)](screenshots/02-dashboard-overview.png)

### Chart 3 · Heatmap: average stay by facility × county (or county × severity)
[![Heatmap](screenshots/03-heatmap.png)](screenshots/03-heatmap.png)

### Chart 4 · Who pays? Payment-type mix and average billing
[![Payer pie and bar](screenshots/04-payer-pie.png)](screenshots/04-payer-pie.png)

### Chart 5 · How long do patients stay? (mean vs median)
[![Length-of-stay histogram](screenshots/05-histogram.png)](screenshots/05-histogram.png)

### EDA & Insights: live answers to the five research questions
[![EDA and insights](screenshots/06-eda-insights.png)](screenshots/06-eda-insights.png)

### Data Cleaning: before and after
[![Data cleaning overview](screenshots/07-data-cleaning.png)](screenshots/07-data-cleaning.png)

[![Data cleaning steps](screenshots/07b-cleaning-steps.png)](screenshots/07b-cleaning-steps.png)

### Problem & Research: background and limits
[![Problem and research](screenshots/08-problem-research.png)](screenshots/08-problem-research.png)

## 4. 🧹 Data preprocessing

All of this happens in `load_and_clean()` in [`app.py`](app.py). It is cached with `@st.cache_data`, so it runs once per session.

| Step | What was done |
|---|---|
| Missing values | Dropped columns with more than 50 % empty values (Birth Weight, Payment Typology 2 and 3) |
| Column names | Renamed unclear headers (e.g. `APR Severity of Illness Description` → `Severity`); dropped ID, zip and constant columns |
| Length of stay | Converted text to numbers (`"120 +"` → 120); removed zero, negative or missing stays |
| Money | Converted `"38,439.59"` strings to floats; removed non-positive charges and costs |
| Categories | Standardised gender, race, ethnicity, age group and severity (ordered categories); fixed the truncated region name `Capital/Adirond`; redacted facilities kept as *Not Disclosed* but left out of county and facility charts |
| Diagnosis codes | Mapped the first three letters of each CCSR code to a body-system category (e.g. `CIR` → Circulatory system) |
| New features | Stay Band, Charge per Day, Cost-to-Charge Ratio, Payer Group, Dx Category |
| Outliers | Flagged charges outside 1.5 × IQR fences (log scale) and stays above the 99th percentile; a sidebar switch removes them from every chart |

## 5. 🔌 Integration details

How the pieces fit together:

```mermaid
flowchart LR
    A[("data/hospital_sample.csv.gz<br/>5 % sample · 33 columns")] -->|"pandas.read_csv<br/>(all text, nothing mangled)"| B["load_and_clean()<br/>cached with @st.cache_data"]
    B --> C["apply_filters()<br/>sidebar choices → boolean mask"]
    C --> D["chart_*() with Plotly Express<br/>research_answers() · describe_numbers()"]
    D --> E["Streamlit layout<br/>KPI cards + 4 tabs"]
    L["Login gate<br/>st.session_state"] --> E
    T[".streamlit/config.toml<br/>+ injected CSS theme"] --> E
```

| Library | Used for |
|---|---|
| `streamlit` | App layout, sidebar filters, tabs, login state, caching and deployment |
| `pandas` | Loading, cleaning, `groupby`, `pivot_table`, categorical types |
| `numpy` | Log transforms, confidence intervals, masks |
| `plotly` | The interactive charts (Plotly Express) |

**Login.** The demo account (`demo` / `demo123`) and guest mode work out of the box. Credentials can be overridden with Streamlit secrets (`st.secrets`) without changing the code. The login is a demo access screen, not a security feature: the data is public and de-identified.

## 6. 📁 Repository structure

```
.
├── app.py                    # the whole dashboard (cleaning, charts, tabs, login)
├── requirements.txt          # Python packages for Streamlit Cloud
├── README.md
├── .streamlit/
│   └── config.toml           # dark theme colours
├── assets/                   # login and dashboard background images, logos
├── data/
│   ├── hospital_sample.csv.gz   # 5 % sample of the SPARCS 2021 file (about 6 MB)
│   └── README.md
├── scripts/
│   └── make_sample.py        # re-creates the sample from the full 794 MB file
└── screenshots/              # images used in this README
```

## 7. 💻 Run it on your own computer

```bash
git clone https://github.com/tanmaythakur09/IADAI202-1000389-TanmayKunalThakur.git
cd IADAI202-1000389-TanmayKunalThakur
pip install -r requirements.txt
python -m streamlit run app.py
```

The app opens at http://localhost:8501.

## 8. 🚀 Deployment instructions (Streamlit Community Cloud)

1. Push this repository to GitHub (make sure `data/hospital_sample.csv.gz` is included).
2. Go to **https://share.streamlit.io** and sign in with GitHub.
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Choose this repository, branch `main`, and main file path `app.py`.
5. Pick an app URL (this project uses `mediscope-nexus`) and click **Deploy**. The first build takes a few minutes while it installs `requirements.txt`.
6. Every time you push a change to `main`, the live app updates by itself. The link never changes.

## 9. ⚠️ Limitations

- The data has **no patient ID or readmission flag**, so readmission rates cannot be calculated. Length of stay, charges and payer mix are analysed instead.
- Results use a **5 % random sample**, so very small groups (one county or a rare diagnosis) can be noisy. Use the *minimum cases* slider and the blank-cell rule in the heatmaps.
- Charges are billed amounts, not what insurers actually paid.

## 10. 📚 Sources

- [NY SPARCS: Statewide Planning and Research Cooperative System](https://www.health.ny.gov/statistics/sparcs/)
- [AHRQ HCUP: Clinical Classifications Software Refined (CCSR)](https://hcup-us.ahrq.gov/toolssoftware/ccsr/ccs_refined.jsp)
- [Streamlit blog: Improving healthcare management with Streamlit](https://blog.streamlit.io/improving-healthcare-management-with-streamlit/)
- [Plotly Express documentation](https://plotly.com/python/plotly-express/)

---

<div align="center">

Built by **Tanmay Kunal Thakur** · Viraj International School · SA-1, Mathematics for AI-II (CRS: Artificial Intelligence)

</div>
