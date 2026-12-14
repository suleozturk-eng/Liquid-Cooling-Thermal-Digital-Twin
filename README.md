# 💧 Real-Time Thermo-Hydraulic Digital Twin for Direct-to-Chip Liquid Cooling

[![Live Demo](https://shields.io)](https://streamlit.app)
[![Python](https://shields.io)](https://python.org)
[![OpenFOAM](https://shields.io)](https://openfoam.org)
[![Scikit-Learn](https://shields.io)](https://scikit-learn.org)
[![License](https://shields.io)](LICENSE)

> **Accelerating 3D Boussinesq CFD simulations from ~44 seconds to 1.12 milliseconds (~39,345x speedup) for real-time AI server thermal safety and pump energy optimization.**
> 
> 🔗 **Interactive Live App:** [https://streamlit.app] (https://liquid-cooling-digital-twin.streamlit.app)

![Performance and Operating Envelope](assets/performance_chart.png)

---

## 📌 Project Overview & Engineering Problem
Next-generation AI servers and high-density GPU/CPU packages generate extreme heat fluxes that exceed the physical limits of traditional air cooling. While **Direct-to-Chip Liquid Cooling** cold plates offer superior heat dissipation, real-time data center control loops face two coupled challenges:
1. **Thermal Safety:** Keeping maximum chip surface temperature (\(T_{\text{chip,max}}\)) strictly below the **85 °C** silicon limit (with an **80 °C** operational safety guardrail).
2. **Hydraulic Efficiency:** Minimizing channel pressure drop (Δ P) to reduce Cooling Distribution Unit (CDU) pump power consumption and data center PUE.

High-fidelity 3D CFD simulations require ~44 seconds per operating point, creating a bottleneck for real-time closed-loop control. This project bridges that gap by developing a **dual-output Machine Learning Surrogate Digital Twin** trained on automated **OpenFOAM 14** 3D simulations.

---

## ⚙️ System Architecture & Workflow

```text
┌───────────────────────────┐      ┌──────────────────────────┐      ┌──────────────────────────┐
│   3D CFD Physics Engine   │      │  Parametric DOE & ML     │      │  Real-Time Digital Twin  │
│  • OpenFOAM 14 (fluid)    │ ───▶ │  • Latin Hypercube (25)  │ ───▶ │  • 1.12 ms Inference     │
│  • 25k Orthogonal Mesh    │      │  • StandardScaler + LOOCV│      │  • 80°C Safety Guardrail │
│  • Steady Boussinesq Flow │      │  • Ridge & SVR (RBF)     │      │  • Interactive UI        │
└───────────────────────────┘      └──────────────────────────┘      └──────────────────────────┘
```

### CFD Physical Setup Summary
* **Domain:** 100 mm × 50 mm × 10 mm cold plate channel (50 × 25 × 20 = 25,000 hexahedral cells, 100% orthogonal).
* **Coolant:** Water at 25 °C (298.15 K, ρ₀ = 997 kg/m³, \(c_p = 4182\text{ J/kg}\cdot\text{K}\), μ = 8.9 × 10⁻⁴ Pa⋅s, Pr = 6.13).
* **Solver:** `foamRun -solver fluid` (steady-state Boussinesq formulation, 4-core MPI parallel execution).

### 🔬 3D OpenFOAM 14 CFD Physics Reference (Ground Truth)
![3D Thermo-Hydraulic CFD Field](final_makale_cfd_temiz.png)

*3D velocity streamlines (U) and localized thermal boundary layer development (T) along the cold plate interface simulated in OpenFOAM 14 (`foamRun -solver fluid`), serving as ground-truth training physics for the surrogate model.*

---

## 📊 Validation Results (LOOCV) & Benchmark

Leave-One-Out Cross-Validation (LOOCV) across the 25-point Latin Hypercube Sampling (LHS) design space:

| Model / Algorithm | \(T_{\text{chip,max}}\) MAE | \(T_{\text{chip,max}}\) R² | Δ P MAE | Δ P R² | Engineering Assessment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Ridge Regression** | **± 3.54 °C** | **97.41%** | ± 6.00 Pa | **97.93%** | Captures dominant linear energy balance & pressure gradient |
| **SVR (RBF Kernel)** | ± 4.05 °C | 96.26% | **± 4.59 Pa** | 97.08% | Lowest absolute hydraulic pressure drop error |
| **Gaussian Process (GPR)** | ± 31.57 °C | -8.54% | ± 44.31 Pa | -8.57% | Kernel length-scale overfitting in sparse 25-sample space |

### Classical 3D CFD vs. Real-Time Digital Twin Benchmark

| Evaluation Metric | Classical 3D CFD (OpenFOAM 14) | Thermo-Hydraulic Digital Twin (Ridge / SVR) | Engineering Gain / Trade-Off |
| :--- | :--- | :--- | :--- |
| **Execution Latency** | ~44,000 ms (44 s / scenario) | **1.12 ms** / inference | **~39,345x speedup** (Real-time inference) |
| **Spatial Resolution** | Full 3D flow & thermal fields (25k cells) | Key control scalars (\(T_{\text{chip,max}}\), Δ P) | Filters out heavy 3D data for pure control outputs |
| **Hardware Requirement** | Multi-core CPU Workstation / HPC | Edge CPU, Industrial PLC, or MCU (<10 MB RAM) | Deployable on low-cost edge hardware without GPUs |
| **Real-Time PLC / CDU Ready** | ❌ No (Offline design only) | ✅ **Yes (Sub-10 ms closed-loop)** | Active thermal throttling prevention |

---

## 🛠️ Engineering Assumptions, Scope & Phase-2 Roadmap

To ensure transparent engineering interpretation, the current Phase-1 baseline model operates under the following defined boundaries:

* **Baseline Channel Geometry:** Validated on a single-channel benchmark cold plate (100 × 50 × 10 mm) to isolate fundamental thermo-hydraulic surrogate accuracy before scaling to high-density micro-channel / pin-fin arrays.
* **5 °C Operational Safety Guardrail (80 °C vs. 85 °C):** Because the Phase-1 fluid domain applies a direct heat-flux boundary at the chip interface (excluding solid copper spreading resistance and Thermal Interface Material [TIM] contact resistance), an **80 °C** control threshold is enforced to guarantee real-world hardware safety.
* **Phase-2 Roadmap:** Upcoming extensions include multi-region Conjugate Heat Transfer (`chtMultiRegionFoam`), turbulent micro-channel topologies, and transient GPU power-spike modeling via Physics-Informed Neural Networks (PINNs).

---

## 🚀 Quickstart (Run Locally)

1. **Clone the repository:**
   ```bash
   git clone https://github.com<your-username>/Liquid-Cooling-Thermal-Digital-Twin.git
   cd Liquid-Cooling-Thermal-Digital-Twin
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit Digital Twin:**
   ```bash
   streamlit run app.py
   ```

---

## 📁 Repository Structure

```text
Liquid-Cooling-Thermal-Digital-Twin/
├── README.md                    # Project overview, architecture, and engineering scope
├── LICENSE                      # MIT License with Academic Pre-Publication Notice
├── app.py                       # Interactive Streamlit Real-Time Digital Twin dashboard
├── final_makale_cfd_temiz.png   # 3D OpenFOAM velocity streamlines & thermal boundary layer
├── requirements.txt             # Python dependencies
└── assets/
    └── performance_chart.png    # Validation and thermal-hydraulic safety envelope plot
```

---

## 📜 Publication & Intellectual Property Notice
> **Note:** This repository provides the interactive surrogate interface and architectural overview for portfolio and demonstration purposes. The raw 3D CFD parametric dataset, automated OpenFOAM 14 boundary-condition scripts, and full mathematical formulation are currently under preparation for peer-reviewed publication and are withheld until formal publication.
* **AI Assistance Disclosure:** This project and its accompanying preprint were developed through a human–AI collaborative workflow using Google's Large Language Model (LLM) as a drafting and coding assistant for documentation structuring, LaTeX typesetting, UI refactoring, and validation plotting scripts. All OpenFOAM 14 physics configurations, 3D CFD executions, and core thermo-hydraulic findings were independently produced and verified by the author.

For licensing details, please refer to the [LICENSE](LICENSE) file.
