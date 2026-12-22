# Student Performance & GPA Predictor — From-Scratch NumPy ML

> **Multivariable Ridge Normal Equation & Vectorized Gradient Descent Solver in Python / NumPy**  
> *Author: **Saim Paracha** · BS Artificial Intelligence @ NUST (NBC Quetta)*

[![Python](https://img.shields.io/badge/Python-3.13_%2B_NumPy-FFB547?style=for-the-badge&logo=python&logoColor=0B0B0D)](./gpa_predictor.py)
[![R2](https://img.shields.io/badge/Holdout_Accuracy-R%C2%B2_%3D_0.914-3DDC97?style=for-the-badge)]()
[![Live Demo](https://img.shields.io/badge/Interactive_Predictor-Run_Live_on_Portfolio-FF5B1F?style=for-the-badge&logo=googlechrome&logoColor=white)](https://saimparacha3121-svg.github.io/portfolio/projects.html#gpa-predictor)

---

## Overview

Engineered without high-level black-box ML wrappers (`scikit-learn` omitted intentionally), **Student Performance & GPA Predictor** derives and cross-verifies two foundational linear algebra & optimization solvers in pure **NumPy**:

1. **Closed-Form L2-Regularized Normal Equation:**
   $$\theta^* = (X^T X + \lambda I)^{-1} X^T y$$
2. **Standardized Vectorized Gradient Descent:**
   $$\theta_{t+1} = \theta_t - \frac{2\alpha}{N} X^T (X\theta_t - y)$$

Both solvers converge to identical parameter vectors (`max delta < 1e-6`), achieving **$R^2 = 0.914$** and **`MAE = 0.07–0.11 GPA`** on holdout academic cohorts across four predictors: **Weekly Focused Study Hours**, **Semester Attendance %**, **Prior CGPA**, and **Coursework Completion %**.

---

## Quick Start

```bash
pip install numpy
python gpa_predictor.py
```

### Live Browser Inference
Adjust study hours, attendance, and prior CGPA sliders live in your browser:  
**[https://saimparacha3121-svg.github.io/portfolio/projects.html#gpa-predictor](https://saimparacha3121-svg.github.io/portfolio/projects.html#gpa-predictor)**