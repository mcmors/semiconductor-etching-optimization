# Semiconductor Etching Optimization

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://semiconductor-etching-lab.streamlit.app)

### Physics-Based Process Simulation, Machine Learning, Uncertainty Quantification and Bayesian Optimization



**Author:** Michael Chukwuka  
Ph.D. Candidate in Experimental Nuclear Physics | University of Kansas

## Overview

This project develops an end-to-end computational framework for modeling, analyzing and optimizing reactive ion etching of silicon wafers using SF₆ plasma.

The framework integrates reduced-order plasma physics, surface reaction kinetics, spatial wafer simulation, machine learning surrogate models, Monte Carlo uncertainty propagation, global sensitivity analysis and multi-objective Bayesian optimization.

An interactive Streamlit dashboard provides a unified environment for process simulation, scientific visualization, predictive modeling and process optimization.

## Project Objectives

- Develop a physics-informed simulator for semiconductor plasma etching.
- Model spatial etch rate and depth distributions across a 300 mm silicon wafer.
- Generate synthetic simulation datasets using Latin Hypercube Sampling.
- Develop Gaussian Process and PyTorch neural network surrogate models.
- Quantify process and surrogate prediction uncertainties.
- Identify dominant process parameters through Sobol sensitivity analysis.
- Optimize etch rate and wafer uniformity using Bayesian optimization.
- Benchmark computational performance against the physics simulator.

## Computational Architecture

```mermaid
flowchart TD
    A[Process Parameters] --> B[Physics-Based Simulator]
    B --> C[Spatial Wafer Simulation]
    B --> D[Latin Hypercube Sampling]
    D --> E[Gaussian Process Regression]
    D --> F[PyTorch Neural Network]
    B --> G[Monte Carlo Uncertainty Quantification]
    B --> H[Sobol Sensitivity Analysis]
    E --> I[Surrogate Validation]
    F --> I
    B --> J[Sequential Bayesian Optimization]
    J --> K[Pareto Frontier]
    K --> L[Recipe Robustness Verification]
    C --> M[Streamlit Dashboard]
    I --> M
    G --> M
    H --> M
    L --> M
```

## Physical Modeling

The reduced-order simulator incorporates:

- Ideal gas number density and mean free path.
- Fluorine radical density and thermal particle flux.
- Positive ion density and Bohm velocity approximation.
- Ion bombardment energy.
- Arrhenius surface reaction kinetics.
- Langmuir-type surface coverage.
- Chemical etching.
- Physical sputtering.
- Ion-enhanced chemical etching.
- Spatially dependent particle flux distributions.

The simulator evaluates material removal across a 201 × 201 computational grid representing a 300 mm silicon wafer.

## Process Parameters

| Parameter | Minimum | Maximum |
|---|---:|---:|
| Chamber pressure | 10 mTorr | 100 mTorr |
| RF power | 100 W | 1000 W |
| Wafer temperature | 20 °C | 100 °C |
| Gas flow | 20 sccm | 200 sccm |

### Simulation Outputs

- Mean, minimum and maximum etch rate.
- Spatial etch rate distribution.
- Spatial etch depth distribution.
- Etch non-uniformity.
- Coefficient of variation.
- Plasma and surface interaction quantities.

## Spatial Wafer Simulation

### Etch Rate Distribution

![Wafer Etch Rate](results/figures/wafer_etch_rate.png)

### Etch Depth Distribution

![Wafer Etch Depth](results/figures/wafer_etch_depth.png)

### Radial Etch Rate Profile

![Radial Etch Rate](results/figures/radial_etch_rate.png)

## Machine Learning

A dataset of 2,000 synthetic physics simulations was generated using Latin Hypercube Sampling and partitioned into training, validation and independent test subsets.

Two surrogate modeling approaches were implemented:

**Gaussian Process Regression**

- Matérn 5/2 covariance kernel.
- Independent models for etch rate and non-uniformity.
- Probabilistic predictions and uncertainty estimation.

**PyTorch Neural Network**

- Fully connected multilayer perceptron.
- Architecture: 4 → 128 → 128 → 64 → 2.
- SiLU activation functions.
- AdamW optimization.
- Standardized inputs and targets.
- Early stopping and adaptive learning rate scheduling.

## Gaussian Process Validation Results

| Metric | Mean Etch Rate | Non-uniformity |
|---|---:|---:|
| R² | 0.999969 | 0.999937 |
| MAE | 0.109355 | 0.004894 |
| RMSE | 0.245269 | 0.010703 |
| MAPE | 0.1388% | 0.0977% |
| 95% interval coverage | 96% | 96% |

Both Gaussian process models achieved average relative prediction errors below 0.14% on the synthetic validation dataset.

## Global Sensitivity Analysis

A variance-based Sobol sensitivity analysis was conducted using 28,672 physics simulations to investigate six process and spatial model parameters.

| Parameter | Etch Rate Total-Order Index | Non-uniformity Total-Order Index |
|---|---:|---:|
| Pressure | 0.2296 | 0.5118 |
| RF Power | 0.2666 | 0.0799 |
| Temperature | 0.5071 | 0.1082 |
| Gas Flow | 0.0929 | 0.0773 |
| Radical Edge Loss | 0.0004 | 0.2679 |
| Ion Edge Loss | 0.0001 | 0.0490 |

### Mean Etch Rate Sensitivity

![Etch Rate Sensitivity](results/figures/sobol/mean_rate_sobol.png)

### Non-uniformity Sensitivity

![Uniformity Sensitivity](results/figures/sobol/non_uniformity_sobol.png)

### Key Findings

- Wafer temperature was the dominant parameter influencing mean etch rate.
- Chamber pressure was the dominant parameter influencing etch non-uniformity.
- Spatial fluorine radical losses substantially influenced wafer uniformity.
- Parameter interactions contributed to the variability of both optimization objectives.

## Uncertainty Quantification

Monte Carlo simulations propagate assumed uncertainties in operating conditions and spatial flux coefficients.

The framework investigates:

- Process parameter variability.
- Physical model parameter uncertainty.
- Combined uncertainty propagation.
- Gaussian process predictive interval calibration.
- Probability of satisfying illustrative process specifications.
- Optimized recipe robustness.

## Multi-Objective Bayesian Optimization

The optimization framework simultaneously investigates two competing objectives:

1. Maximizing mean etch rate.
2. Minimizing wafer non-uniformity.

The implementation uses sequential Gaussian process modeling, Expected Improvement and randomized objective scalarization.

A random-search baseline provides a comparison under an equivalent physics evaluation budget. Evaluated solutions are used to construct an empirical Pareto frontier and identify candidate operating recipes.

### Pareto Frontier

![Pareto Frontier](results/figures/optimization/pareto_frontier.png)

### Optimization Convergence

![Optimization Convergence](results/figures/optimization/optimization_convergence.png)

## Interactive Dashboard

### Process Simulator

![Process Simulator](docs/screenshots/process_simulator.png)

### Machine Learning Predictions

![ML Predictions](docs/screenshots/ml_predictions.png)

### Global Sensitivity Analysis

![Global Sensitivity](docs/screenshots/global_sensitivity.png)

### Uncertainty Quantification

![Uncertainty](docs/screenshots/uncertainty_analysis.png)

### Process Optimization

![Optimization](docs/screenshots/process_optimization.png)

### Model Performance

![Model Performance](docs/screenshots/model_performance.png)

The Streamlit application includes:

- Interactive wafer simulation.
- Machine learning predictions.
- Global sensitivity analysis.
- Uncertainty quantification.
- Process optimization.
- Model performance and computational benchmarking.


## Technologies

Python | NumPy | SciPy | Pandas | Matplotlib | Scikit-learn | PyTorch | SALib | Streamlit | Plotly | Git

## Installation

Clone the repository:

```bash
git clone https://github.com/mcmors/semiconductor-etching-optimization.git
cd semiconductor-etching-optimization
```

Create and activate a virtual environment on Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Project

Run the physics simulator:

```bash
python main.py
```

Run automated physics verification:

```bash
python -m unittest discover -s tests -v
```

Generate the simulation dataset:

```bash
python -m src.doe
python -m src.eda
python -m src.preprocessing
```

Train machine learning models:

```bash
python -m src.train_gp
python -m src.evaluate_gp
python -m src.train_nn
python -m src.evaluate_nn
python -m src.compare_models
```

Perform uncertainty and sensitivity analysis:

```bash
python -m src.sensitivity
python -m src.uncertainty
python -m src.calibrate_gp
python -m src.reliability
python -m src.global_sensitivity
```

Run Bayesian optimization and benchmarking:

```bash
python -m src.bayesian_optimization
python -m src.test_models
python -m src.benchmark
python -m src.evaluate_optimization
python -m src.robustness
```

Launch the interactive dashboard:

```bash
python -m streamlit run app.py
```

## Scientific Limitations

This project uses a reduced-order, physics-informed simulator with illustrative empirical parameters and simplified spatial particle flux distributions.

Machine learning performance measures agreement with synthetic simulation data rather than experimentally measured semiconductor processing data. Sensitivity rankings and uncertainty estimates depend on the assumed physical model, input ranges and probability distributions.

Future work includes experimental calibration, self-consistent plasma transport modeling, feature-scale etching simulations and uncertainty-aware process optimization.

## Author

Michael Chukwuka

Ph.D. Candidate in Experimental Nuclear Physics  
University of Kansas

Research interests: Computational Physics, Scientific Machine Learning, Monte Carlo Simulations, Uncertainty Quantification and Engineering Process Optimization.