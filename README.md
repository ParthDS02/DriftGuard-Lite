# DriftGuard Lite 🛡️

**Domain:** Machine Learning Operations (MLOps) & Production ML Monitoring  
**Status:** ✅ **Completed**

> *"Autonomous ML drift detection system with multi-agent orchestration, automatic rollback, and real-time alerting"*

![Main Dashboard](Demo/DriftGuard%20Lite%20-%20Monitoring%20Dashboard.png)

---

## 1. 📌 Project Title

**DriftGuard Lite - Production ML Drift & Data Quality Monitor**

---

## 2. 💡 Tagline

*"Your ML models' 24/7 guardian - Detecting drift before it hurts your business"*

---

## 3. ❓ Problem Statement

### The Challenge

In production, ML models fail silently when:
- **Customer behavior changes** → Model predictions become unreliable
- **Market patterns shift** → Accuracy drops without warning
- **Data pipelines break** → Quality issues go undetected
- **Concept drift occurs** → Past patterns no longer apply

**Real-World Impact:**
- Financial losses from bad predictions
- Customer trust erosion
- Delayed detection (days/weeks)
- Manual monitoring = expensive & slow

### Industry Gap

Most organizations lack:
- ✗ Automated drift detection
- ✗ Real-time performance monitoring
- ✗ Autonomous rollback mechanisms
- ✗ Multi-channel alerting

---

## 4. 💡 Solution Approach

### Our Solution: **DriftGuard Lite**

An **intelligent, multi-agent ML monitoring system** that:

1. **Monitors** production data 24/7 for drift and quality issues
2. **Detects** distribution changes using statistical tests (Kolmogorov-Smirnov)
3. **Decides** risk level and recommends actions autonomously
4. **Acts** by rolling back to stable model versions when needed  
5. **Alerts** stakeholders via Gmail + WhatsApp in real-time

### Key Innovation

**Multi-Agent Architecture** - Four specialized AI agents work together:
- 🔍 **Monitor Agent** - Analyzes incoming data
- 🧠 **Decision Agent** - Evaluates risk levels
- ⚙️ **Action Agent** - Executes rollbacks/retraining
- 📢 **Alert Agent** - Notifies stakeholders

---

## 5. 🛠️ Tech Stack

### Core Technologies

| Component | Technology | Purpose |
|-----------|------------|---------|
| **ML Framework** | Scikit-learn | Model training (Random Forest) |
| **Imbalance Handling** | SMOTE (imbalanced-learn) | Balance 0.17% fraud rate |
| **Orchestration** | LangGraph | Multi-agent workflow |
| **MLOps** | MLflow | Experiment tracking & model registry |
| **Drift Detection** | Alibi Detect + SciPy | KS test for distribution shift |
| **API** | FastAPI + Uvicorn | REST endpoints |
| **Alerts** | Gmail SMTP + Meta WhatsApp Cloud API | Dual-channel notifications |
| **Containerization** | Docker | Production deployment |
| **Data Processing** | Pandas + NumPy | Data manipulation |

### Why These Choices?

- **Random Forest**: Handles imbalanced data, no feature scaling needed
- **LangGraph**: Modern multi-agent orchestration (cutting-edge)
- **MLflow**: Industry-standard MLOps tool
- **FastAPI**: High-performance async API
- **KS Test**: Statistical rigor for drift detection

**Cost:** $0 (100% free and open-source!)

---

## 6. ✨ Key Features

### 🎯 Core Capabilities

1. **Autonomous Drift Detection**
   - Kolmogorov-Smirnov statistical test
   - Configurable thresholds (moderate: 0.1, severe: 0.2)
   - Per-feature and aggregate drift scoring

2. **Multi-Agent Orchestration**
   - 4 specialized agents with clear responsibilities
   - Supervisor pattern for coordination
   - Scalable architecture

3. **Intelligent Decision Making**
   - Risk-based action recommendations
   - Consider drift severity + performance degradation
   - Business-aware decisions (not just technical)

4. **Automatic Model Rollback**
   - MLflow registry integration
   - Version-based rollback (Production stage)
   - Zero-downtime failover

5. **Multi-Channel Alerting**
   - Gmail SMTP (free, reliable)
   - WhatsApp Cloud API (1000 free msgs/month)
   - Cooldown logic to prevent spam

6. **Production-Ready API**
   - 5 RESTful endpoints
   - Batch processing with drift analysis
   - Health monitoring
   - Interactive Swagger docs

7. **Interactive Dashboard** ⭐ NEW!
   - Real-time drift visualization (gauge charts)
   - Batch upload & instant analysis
   - Alert testing interface
   - Historical drift trends
   - Model performance metrics
   - Feature-level drift breakdown

8. **Experiment Tracking**
   - MLflow experiment logging
   - Parameter versioning
   - Reproducible training runs
   - Model artifact storage

8. **Docker Containerization**
   - Portable across clouds (AWS, Azure, GCP)
   - Consistent environments
   - Production deployment ready

---

## 7. 📊 Impact & Results

### Model Performance

- **F1 Score:** 85.71% (excellent for fraud detection)
- **AUC-ROC:** 98.95% (near-perfect discrimination)
- **Accuracy:** 99.94% (on 284K transactions)
- **Dataset:** Credit Card Fraud (0.17% fraud rate - highly imbalanced)

### System Performance

- **Drift Detection:** Detected 49% drift score (severe) in test batch
- **Rollback:** Automated rollback executed successfully
- **Alerts:** Both Gmail and WhatsApp delivered within seconds
- **API Response:** <200ms for health checks

### Technical Achievements

✅ **100% automated** drift monitoring  
✅ **Zero manual intervention** for rollback  
✅ **Multi-agent coordination** working flawlessly  
✅ **Production-grade** code quality  
✅ **Fully documented** with diagrams  

### Business Value

- **Prevents revenue loss** from degraded models
- **Reduces manual monitoring** from hours to zero
- **Faster incident response** (seconds vs days)
- **Scalable** to thousands of models

---

## 8. 📸 System Architecture & Visuals

Here is an inside look at how the DriftGuard Lite system operates, including the MLOps tracking and interactive dashboard.

### Drift Monitoring Dashboard
![Secondary Dashboard View](Demo/Dashbord%20.png)

### MLflow Experiment Tracking
![MLflow Run Data](Demo/enchanting-crab-869.png)

### Model Testing & Execution
![Agent Run Execution](Demo/Run.png)
![Random Forest Architecture](Demo/RFModel.png)

---

## 9. 🎥 Live Demo

### Quick Start

**Option 1: One-Click Startup** ⚡ (Easiest)
```bash
# Double-click this file or run:
start_driftguard.bat
```

**All 3 services start automatically!**

**Option 2: Manual Start**
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start MLflow UI (Terminal 1)
mlflow ui

# 3. Start FastAPI (Terminal 2)
uvicorn api:app --reload

# 4. Start Dashboard (Terminal 3)
streamlit run dashboard.py
```

### Service URLs

- **🎨 Dashboard:** http://localhost:8501 ⭐ **START HERE!**
- **MLflow UI:** http://localhost:5000
- **FastAPI Docs:** http://localhost:8000/docs
- **API Health:** http://localhost:8000/health

### Demo Scenarios

**Test Drift Detection:**
```bash
python monitoring/drift_check.py data/incoming/batch_003.csv
```

**Output:**
```
Drift Score: 0.4900 🔴 SEVERE
Drifted Features: 10/30
```

**Test Full Workflow:**
```bash
python graph/workflow.py
```

**Output:**
- ✅ Drift detected (49%)
- ✅ Automatic rollback executed
- ✅ Gmail + WhatsApp alerts sent

---

## 10. 📚 Documentation

### Complete Guides

- **[Walkthrough](https://github.com/parthbmistry/driftguard-lite/blob/main/WALKTHROUGH.md)** - Full implementation details
- **[Interview Guide](INTERVIEW_GUIDE.md)** - Q&A preparation
- **[API Docs](http://localhost:8000/docs)** - Interactive Swagger UI

### Code Structure

```
driftguard-lite/
├── data/                  # Dataset & drift scenarios
├── model/                 # ML training scripts
├── monitoring/            # Drift detection & alerts
├── graph/                 # Multi-agent system
│   ├── agents/            # 4 specialized agents
│   ├── tools/             # Agent tools
│   └── workflow.py        # Orchestrator
├── images/                # Architecture diagrams
├── api.py                 # FastAPI server
├── config.py              # Configuration
├── Dockerfile             # Container definition
└── README.md              # This file
```

### Setup Guide

**Environment Configuration:**
```env
GMAIL_USER=your.email@gmail.com
GMAIL_APP_PASSWORD=xxxx xxxx xxxx xxxx
WHATSAPP_TOKEN=EAAyour_token
WHATSAPP_PHONE_ID=123456789
```

**Data Preparation:**
```bash
python prepare_data.py
```

**Model Training:**
```bash
python model/train.py
```

---

## 11. 🔮 Future Enhancements

### Phase 2 Roadmap

1. **Kubernetes Orchestration**
   - Helm charts for deployment
   - Auto-scaling based on load
   - Service mesh integration

2. **Advanced Drift Detection**
   - PSI (Population Stability Index)
   - Wasserstein distance
   - Feature-level drift tracking
   - Trend analysis over time

3. **Monitoring Dashboard**
   - Grafana visualizations
   - Real-time drift metrics
   - Alert history timeline
   - Model performance trends

4. **Automated Retraining**
   - Airflow DAG for scheduled retraining
   - Trigger on persistent drift
   - A/B testing framework
   - Canary deployments

5. **CI/CD Pipeline**
   - GitHub Actions for testing
   - Auto-build Docker images
   - Automated deployment
   - Integration tests

6. **Model Explainability**
   - SHAP values for predictions
   - Feature importance tracking
   - Drift causality analysis

7. **Multi-Model Support**
   - Monitor multiple models
   - Centralized dashboard
   - Cross-model drift comparison

8. **Enhanced Alerting**
   - Slack integration
   - PagerDuty for critical alerts
   - Custom webhook support
   - Alert escalation workflows

---

## 12. 🚧 Challenges & Solutions

### Challenge 1: Extreme Class Imbalance (0.17% fraud)

**Problem:** Model would just predict "not fraud" for everything and achieve 99.83% accuracy!

**Solution:**
- Applied **SMOTE** (Synthetic Minority Over-sampling)
- Balanced training set from 344 to 199K fraud samples
- Used `class_weight='balanced'` in Random Forest
- **Result:** Model learned fraud patterns (F1: 85.7%)

---

### Challenge 2: Multi-Agent Coordination

**Problem:** Ensuring 4 agents work together without conflicts.

**Solution:**
- Implemented **supervisor pattern** with LangGraph
- Clear agent responsibilities (separation of concerns)
- Defined state machine with explicit transitions
- **Result:** Smooth orchestration, no race conditions

---

### Challenge 3: WhatsApp API Integration

**Problem:** Free WhatsApp APIs are limited and tokens expire.

**Solution:**
- Used **Meta WhatsApp Cloud API** (1000 free msgs/month)
- Implemented token refresh reminders
- Added **requests library** for direct HTTP calls (simpler than SDK)
- Fallback to email-only mode if WhatsApp fails
- **Result:** Reliable dual-channel alerting

---

### Challenge 4: Drift Detection Accuracy

**Problem:** How to distinguish real drift from normal variance?

**Solution:**
- Applied **Kolmogorov-Smirnov statistical test** (p < 0.05)
- Set **two thresholds** (moderate: 0.1, severe: 0.2)
- Checked **multiple features** (10/30 drifted = severe)
- Combined drift with performance degradation
- **Result:** Low false positives, high sensitivity

---

### Challenge 5: Python Environment Issues (Post-Restart)

**Problem:** After Docker install, pandas wasn't found despite being installed.

**Solution:**
- Diagnosed **multiple Python installations** conflict
- Found broken `.venv` without pip
- **Removed virtual environment**, used global Python
- Used `python -m pip` to ensure correct installation
- **Result:** Clean environment, all imports working

---

### Challenge 6: Production Readiness

**Problem:** Moving from "works on my laptop" to production-ready.

**Solution:**
- **Docker containerization** for portability
- **MLflow Model Registry** for versioning
- **Environment variables** (`.env`) for config
- **FastAPI** for scalable API
- Comprehensive error handling
- **Result:** Can deploy to any cloud platform

---

## 📞 Contact & Links

**Created by:** Parth B Mistry  
**Email:** parthmistry221@gmail.com  
**LinkedIn:** [linkedin.com/in/parthbmistry](https://linkedin.com/in/parthbmistry)  
**GitHub:** [github.com/parthbmistry](https://github.com/parthbmistry)

---

## ⭐ Acknowledgments

- **Dataset:** [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Inspired by:** Real-world ML production challenges
- **Built with:** Love for MLOps and production ML systems

---

## 📄 License

MIT License - Free for personal and commercial use

---

<div align="center">

### 🏆 **DriftGuard Lite - Because your ML models deserve better monitoring** 🛡️

*Built with Python • FastAPI • MLflow • LangGraph • Docker*

**100% Free • Open Source • Production-Ready**

</div>
