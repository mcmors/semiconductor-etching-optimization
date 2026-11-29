
"""
Interactive semiconductor etching simulation,
machine learning and process optimization dashboard.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import plotly.express as px
import plotly.graph_objects as go

import streamlit as st

from src.simulator import simulate_wafer
from src.physics import ion_energy
from src.neural_network import EtchingNN
from src.preprocessing import FEATURES, TARGETS


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Semiconductor Etching Lab",
    page_icon="⚛️",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

st.title("Semiconductor Etching Lab")

st.markdown(
    "### Physics-Based Simulation, Machine "
    "Learning and Process Optimization"
)

st.caption(
    "SF6 plasma etching of a 300 mm silicon wafer"
)


# ==========================================
# 2. LOAD TRAINED MODELS
# ==========================================

@st.cache_resource
def load_gp():

    scaler = joblib.load(
        MODELS / "input_scaler.joblib"
    )

    gp_rate = joblib.load(
        MODELS / "gp_mean_rate.joblib"
    )

    gp_nu = joblib.load(
        MODELS / "gp_non_uniformity.joblib"
    )

    return scaler, gp_rate, gp_nu


@st.cache_resource
def load_nn():

    input_scaler = joblib.load(
        MODELS / "input_scaler.joblib"
    )

    target_scaler = joblib.load(
        MODELS / "target_scaler.joblib"
    )

    model = EtchingNN()

    model.load_state_dict(
        torch.load(
            MODELS / "etching_nn.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    return input_scaler, target_scaler, model


# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def read_results(filename):

    path = RESULTS / filename

    if path.exists():

        return pd.read_csv(path)

    st.warning(f"Missing result: {filename}")

    return None


def display_image(relative_path):

    path = RESULTS / relative_path

    if path.exists():

        st.image(str(path))

    else:

        st.info(f"Plot unavailable: {relative_path}")


def show_table(df):

    if df is not None:

        st.dataframe(
            df.round(5),
            hide_index=True,
            use_container_width=True
        )


@st.cache_data(max_entries=32)
def run_simulation(
    pressure, power, temperature,
    flow, etch_time
):

    return simulate_wafer(
        pressure_mTorr=pressure,
        power_W=power,
        temperature_C=temperature,
        flow_sccm=flow,
        etch_time=etch_time,
        grid_size=201
    )


# ==========================================
# 4. SIDEBAR
# ==========================================

st.sidebar.header("Navigation")

page = st.sidebar.radio(
    "Select Analysis",
    [
        "Process Simulator",
        "ML Predictions",
        "Global Sensitivity",
        "Uncertainty Analysis",
        "Process Optimization",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.header("Process Parameters")

pressure = st.sidebar.slider(
    "Chamber Pressure (mTorr)",
    10.0, 100.0, 30.0, 0.5
)

power = st.sidebar.slider(
    "RF Power (W)",
    100.0, 1000.0, 500.0, 10.0
)

temperature = st.sidebar.slider(
    "Wafer Temperature (°C)",
    20.0, 100.0, 60.0, 0.5
)

flow = st.sidebar.slider(
    "Gas Flow (sccm)",
    20.0, 200.0, 100.0, 1.0
)

etch_time = st.sidebar.slider(
    "Etching Time (min)",
    1.0, 20.0, 5.0, 0.5
)

st.sidebar.divider()

st.sidebar.info(
    "Reduced-order physics model. "
    "Results are based on synthetic simulations, "
    "not experimentally calibrated reactor data."
)

inputs = pd.DataFrame(
    [[pressure, power, temperature, flow]],
    columns=FEATURES
)


# ==========================================
# PAGE 1: PROCESS SIMULATOR
# ==========================================

if page == "Process Simulator":

    st.header("Interactive Wafer Simulation")

    result = run_simulation(
        pressure,
        power,
        temperature,
        flow,
        etch_time
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Mean Etch Rate",
        f"{result['mean_rate']:.2f} nm/min"
    )

    col2.metric(
        "Non-uniformity",
        f"{result['non_uniformity']:.2f}%"
    )

    col3.metric(
        "Mean Etch Depth",
        f"{result['mean_depth']:.2f} nm"
    )

    col4.metric(
        "Ion Energy",
        f"{ion_energy(pressure, power):.2f} eV"
    )

    st.divider()

    col1, col2 = st.columns(2)

    # Etch rate wafer map
    with col1:

        fig, ax = plt.subplots(figsize=(7, 6))

        image = ax.imshow(
            result["etch_rate_map"],
            extent=[-150, 150, -150, 150],
            origin="lower",
            cmap="viridis"
        )

        fig.colorbar(
            image,
            ax=ax,
            label="Etch Rate (nm/min)"
        )

        ax.set_title("Spatial Etch Rate")
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_aspect("equal")

        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    # Etch depth wafer map
    with col2:

        fig, ax = plt.subplots(figsize=(7, 6))

        image = ax.imshow(
            result["etch_depth_map"],
            extent=[-150, 150, -150, 150],
            origin="lower",
            cmap="plasma"
        )

        fig.colorbar(
            image,
            ax=ax,
            label="Etch Depth (nm)"
        )

        ax.set_title("Spatial Etch Depth")
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_aspect("equal")

        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    # Interactive radial distribution
    rate_map = result["etch_rate_map"]

    center = rate_map.shape[0] // 2

    radial_distance = (
        result["X"][center, center:] * 1000
    )

    radial_rate = rate_map[center, center:]

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=radial_distance,
            y=radial_rate,
            mode="lines",
            name="Radial Etch Rate"
        )
    )

    fig.add_hline(
        y=result["mean_rate"],
        line_dash="dash",
        line_color="red",
        annotation_text="Wafer Mean"
    )

    fig.update_layout(
        title="Radial Etch Rate Distribution",
        xaxis_title="Radial Distance (mm)",
        yaxis_title="Etch Rate (nm/min)"
    )

    st.plotly_chart(
        fig, use_container_width=True
    )

    # Download current simulation data
    mask = result["mask"]

    wafer_data = pd.DataFrame({
        "x_mm": result["X"][mask] * 1000,
        "y_mm": result["Y"][mask] * 1000,

        "etch_rate_nm_min":
            result["etch_rate_map"][mask],

        "etch_depth_nm":
            result["etch_depth_map"][mask]
    })

    st.download_button(
        "Download Wafer Simulation Data",
        wafer_data.to_csv(index=False),
        file_name="wafer_simulation.csv",
        mime="text/csv"
    )


# ==========================================
# PAGE 2: MACHINE LEARNING PREDICTIONS
# ==========================================

elif page == "ML Predictions":

    st.header("Machine Learning Surrogate Models")

    physics = run_simulation(
        pressure, power, temperature,
        flow, etch_time
    )

    predictions = [{
        "Model": "Physics Simulator",

        "Etch Rate (nm/min)":
            physics["mean_rate"],

        "Non-uniformity (%)":
            physics["non_uniformity"]
    }]

    # Gaussian process prediction
    try:

        scaler, gp_rate, gp_nu = load_gp()

        scaled = scaler.transform(inputs)

        rate, rate_std = gp_rate.predict(
            scaled, return_std=True
        )

        nu, nu_std = gp_nu.predict(
            scaled, return_std=True
        )

        predictions.append({
            "Model": "Gaussian Process",
            "Etch Rate (nm/min)": rate[0],
            "Non-uniformity (%)": nu[0]
        })

        st.subheader("Gaussian Process Predictions")

        col1, col2 = st.columns(2)

        col1.metric(
            "Predicted Etch Rate",
            f"{rate[0]:.3f} nm/min"
        )

        col1.caption(
            f"95% interval: "
            f"{rate[0]-1.96*rate_std[0]:.3f} to "
            f"{rate[0]+1.96*rate_std[0]:.3f} nm/min"
        )

        col2.metric(
            "Predicted Non-uniformity",
            f"{nu[0]:.3f}%"
        )

        col2.caption(
            f"95% interval: "
            f"{nu[0]-1.96*nu_std[0]:.3f} to "
            f"{nu[0]+1.96*nu_std[0]:.3f}%"
        )

    except FileNotFoundError:

        st.warning("Gaussian process models missing.")

    # Neural network prediction
    try:

        scaler, target_scaler, model = load_nn()

        scaled = scaler.transform(inputs)

        tensor = torch.tensor(
            scaled,
            dtype=torch.float32
        )

        with torch.inference_mode():

            output = model(tensor).numpy()

        prediction = target_scaler.inverse_transform(
            output
        )[0]

        predictions.append({
            "Model": "Neural Network",

            "Etch Rate (nm/min)":
                prediction[0],

            "Non-uniformity (%)":
                prediction[1]
        })

    except FileNotFoundError:

        st.warning("Neural network model missing.")

    # Compare all available predictions
    st.subheader("Model Prediction Comparison")

    comparison = pd.DataFrame(predictions)

    show_table(comparison)

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            comparison,
            x="Model",
            y="Etch Rate (nm/min)",
            color="Model",
            title="Etch Rate Comparison"
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

    with col2:

        fig = px.bar(
            comparison,
            x="Model",
            y="Non-uniformity (%)",
            color="Model",
            title="Non-uniformity Comparison"
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

    st.caption(
        "GP intervals represent surrogate prediction "
        "uncertainty, not total manufacturing uncertainty."
    )


# ==========================================
# PAGE 3: GLOBAL SENSITIVITY
# ==========================================

elif page == "Global Sensitivity":

    st.header("Sobol Global Sensitivity Analysis")

    st.caption(
        "Analysis based on 28,672 physics simulations."
    )

    df = read_results("sobol_indices.csv")

    if df is not None:

        target = st.selectbox(
            "Select Target",
            ["mean_rate", "non_uniformity"]
        )

        subset = df[
            df["target"] == target
        ].sort_values(
            "ST", ascending=False
        )

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=subset["parameter"],
                y=subset["S1"],
                error_y=dict(
                    type="data",
                    array=subset["S1_conf"]
                ),
                name="First-order"
            )
        )

        fig.add_trace(
            go.Bar(
                x=subset["parameter"],
                y=subset["ST"],
                error_y=dict(
                    type="data",
                    array=subset["ST_conf"]
                ),
                name="Total-order"
            )
        )

        fig.update_layout(
            title=f"Sobol Indices: {target}",
            barmode="group",
            yaxis_title="Sensitivity Index"
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

        dominant = subset.iloc[0]

        st.metric(
            "Dominant Parameter",
            dominant["parameter"],
            f"ST = {dominant['ST']:.4f}"
        )

        show_table(subset)

        display_image(
            f"figures/sobol/{target}_interactions.png"
        )

    st.caption(
        "Sensitivity rankings depend on assumed "
        "input ranges and distributions."
    )


# ==========================================
# PAGE 4: UNCERTAINTY ANALYSIS
# ==========================================

elif page == "Uncertainty Analysis":

    st.header("Uncertainty Quantification")

    st.subheader("Monte Carlo Uncertainty Summary")

    show_table(
        read_results("uncertainty_summary.csv")
    )

    col1, col2 = st.columns(2)

    with col1:

        display_image(
            "figures/uncertainty/"
            "mean_rate_uncertainty.png"
        )

    with col2:

        display_image(
            "figures/uncertainty/"
            "non_uniformity_uncertainty.png"
        )

    st.subheader("GP Uncertainty Calibration")

    display_image(
        "figures/uncertainty/gp_calibration.png"
    )

    st.subheader("Process Reliability")

    reliability = read_results(
        "process_reliability.csv"
    )

    show_table(reliability)

    if reliability is not None:

        fig = px.bar(
            reliability,
            x="scenario",
            y="joint_pass_percent",
            color="scenario",
            title="Simulated Process Reliability"
        )

        fig.update_yaxes(range=[0, 100])

        st.plotly_chart(
            fig, use_container_width=True
        )

    st.caption(
        "Acceptance criteria and parameter "
        "uncertainties are illustrative assumptions."
    )


# ==========================================
# PAGE 5: PROCESS OPTIMIZATION
# ==========================================

elif page == "Process Optimization":

    st.header("Multi-objective Bayesian Optimization")

    st.subheader("Optimized Process Recipes")

    recipes = read_results(
        "optimized_recipes.csv"
    )

    show_table(recipes)

    bo = read_results(
        "bayesian_optimization.csv"
    )

    random = read_results(
        "random_optimization.csv"
    )

    if bo is not None and random is not None:

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=random["non_uniformity"],
                y=random["mean_rate"],
                mode="markers",
                name="Random Search",
                opacity=0.5
            )
        )

        fig.add_trace(
            go.Scatter(
                x=bo["non_uniformity"],
                y=bo["mean_rate"],
                mode="markers",
                name="Bayesian Optimization",
                opacity=0.6
            )
        )

        pareto = bo[
            bo["pareto_optimal"] == True
        ].sort_values("non_uniformity")

        fig.add_trace(
            go.Scatter(
                x=pareto["non_uniformity"],
                y=pareto["mean_rate"],
                mode="lines+markers",
                name="Pareto Frontier",
                line=dict(width=3)
            )
        )

        fig.update_layout(
            title="Process Optimization Trade-off",
            xaxis_title="Non-uniformity (%)",
            yaxis_title="Mean Etch Rate (nm/min)"
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

    st.subheader("Optimization Convergence")

    display_image(
        "figures/optimization/"
        "optimization_convergence.png"
    )

    st.subheader("Performance Improvements")

    show_table(
        read_results(
            "optimization_improvements.csv"
        )
    )

    display_image(
        "figures/optimization/"
        "baseline_vs_optimized_wafer.png"
    )

    st.subheader("Optimized Recipe Robustness")

    show_table(
        read_results("robustness_results.csv")
    )

    # Inspect a selected optimized recipe
    if recipes is not None and not recipes.empty:

        st.subheader("Explore Optimized Recipe")

        selected = st.selectbox(
            "Choose Recipe",
            recipes["recipe"].tolist()
        )

        row = recipes.loc[
            recipes["recipe"] == selected
        ].iloc[0]

        recipe = {
            feature: float(row[feature])
            for feature in FEATURES
        }

        show_table(
            pd.DataFrame([recipe])
        )

        result = run_simulation(
            recipe["pressure_mTorr"],
            recipe["power_W"],
            recipe["temperature_C"],
            recipe["flow_sccm"],
            etch_time
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Optimized Etch Rate",
            f"{result['mean_rate']:.2f} nm/min"
        )

        col2.metric(
            "Optimized Non-uniformity",
            f"{result['non_uniformity']:.2f}%"
        )

        fig, ax = plt.subplots(figsize=(7, 6))

        image = ax.imshow(
            result["etch_rate_map"],
            extent=[-150, 150, -150, 150],
            origin="lower",
            cmap="viridis"
        )

        fig.colorbar(
            image,
            ax=ax,
            label="Etch Rate (nm/min)"
        )

        ax.set_title(selected)
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_aspect("equal")

        st.pyplot(fig)
        plt.close(fig)


# ==========================================
# PAGE 6: MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.header("Surrogate Model Performance")

    st.subheader("Independent Test Results")

    metrics = read_results(
        "test_metrics.csv"
    )

    show_table(metrics)

    if metrics is not None:

        col1, col2 = st.columns(2)

        with col1:

            fig = px.bar(
                metrics,
                x="target",
                y="MAPE_percent",
                color="model",
                barmode="group",
                title="Prediction Error"
            )

            st.plotly_chart(
                fig, use_container_width=True
            )

        with col2:

            fig = px.bar(
                metrics,
                x="target",
                y="R2",
                color="model",
                barmode="group",
                title="R2 Performance"
            )

            st.plotly_chart(
                fig, use_container_width=True
            )

    st.subheader("Computational Benchmark")

    benchmark = read_results(
        "computational_benchmark.csv"
    )

    show_table(benchmark)

    if benchmark is not None:

        fig = px.line(
            benchmark,
            x="batch_size",
            y="speedup",
            color="model",
            markers=True,
            log_x=True,
            log_y=True,
            title="Computational Speedup"
        )

        fig.add_hline(
            y=1,
            line_dash="dash",
            annotation_text="Physics Reference"
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

    st.subheader("Neural Network Training")

    display_image(
        "figures/nn/learning_curve.png"
    )

    st.subheader("Independent Test Parity Plots")

    col1, col2 = st.columns(2)

    with col1:

        display_image(
            "figures/testing/"
            "mean_rate_test_parity.png"
        )

    with col2:

        display_image(
            "figures/testing/"
            "non_uniformity_test_parity.png"
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    "**Developed by Michael Chukwuka** | "
    "PhD Candidate in Experimental Nuclear Physics"
)

st.caption(
    "Computational Physics | Semiconductor "
    "Process Simulation | Machine Learning | "
    "Uncertainty Quantification | Bayesian Optimization"
)

st.caption(
    "Research portfolio project"
)
