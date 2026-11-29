
"""
Multi-objective Bayesian optimization for
semiconductor plasma etching.

Uses Gaussian processes, randomized objective
scalarization and Expected Improvement.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import qmc, norm

from sklearn.gaussian_process import (
    GaussianProcessRegressor
)

from sklearn.gaussian_process.kernels import (
    ConstantKernel,
    Matern
)

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.simulator import simulate_wafer


# ==========================================
# 1. OPTIMIZATION CONFIGURATION
# ==========================================

SEED = 42

N_INITIAL = 32
N_ITERATIONS = 100
N_CANDIDATES = 4096

FEATURES = [
    "pressure_mTorr",
    "power_W",
    "temperature_C",
    "flow_sccm"
]

LOWER = np.array(
    [10, 100, 20, 20],
    dtype=float
)

UPPER = np.array(
    [100, 1000, 100, 200],
    dtype=float
)

BASELINE = np.array(
    [30, 500, 60, 100],
    dtype=float
)

OUTPUT_DIR = Path(
    "results/figures/optimization"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. PARAMETER NORMALIZATION
# ==========================================

def normalize(x):

    return (x - LOWER) / (UPPER - LOWER)


def denormalize(x):

    return LOWER + x * (UPPER - LOWER)


# ==========================================
# 3. PHYSICS OBJECTIVE FUNCTION
# ==========================================

def evaluate_physics(x):

    physical_x = denormalize(x)

    inputs = dict(
        zip(FEATURES, physical_x)
    )

    result = simulate_wafer(
        **inputs,
        etch_time=5.0,
        grid_size=201
    )

    return np.array([
        result["mean_rate"],
        result["non_uniformity"]
    ])


# ==========================================
# 4. GAUSSIAN PROCESS MODEL
# ==========================================

def create_gp():

    kernel = ConstantKernel(
        1.0,
        constant_value_bounds="fixed"
    ) * Matern(
        length_scale=np.ones(4) * 0.5,
        length_scale_bounds="fixed",
        nu=2.5
    )

    return GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-6,
        normalize_y=True,
        optimizer=None,
        random_state=SEED
    )


# ==========================================
# 5. EXPECTED IMPROVEMENT
# ==========================================

def expected_improvement(
    mean,
    std,
    best,
    xi=0.01
):

    std = np.maximum(std, 1e-12)

    improvement = mean - best - xi

    z = improvement / std

    ei = (
        improvement * norm.cdf(z)
        + std * norm.pdf(z)
    )

    return np.maximum(ei, 0.0)


# ==========================================
# 6. PARETO FRONTIER
# ==========================================

def pareto_mask(y):

    n = len(y)

    mask = np.ones(n, dtype=bool)

    for i in range(n):

        # Higher rate is better
        # Lower non-uniformity is better
        dominates = (
            (y[:, 0] >= y[i, 0])
            & (y[:, 1] <= y[i, 1])
            & (
                (y[:, 0] > y[i, 0])
                | (y[:, 1] < y[i, 1])
            )
        )

        if np.any(dominates):

            mask[i] = False

    return mask


# ==========================================
# 7. BAYESIAN OPTIMIZATION
# ==========================================

def run_optimization():

    rng = np.random.default_rng(SEED)

    # Initial experimental design
    sampler = qmc.LatinHypercube(
        d=4,
        seed=SEED
    )

    X_initial = sampler.random(
        n=N_INITIAL - 1
    )

    # Include known baseline recipe
    X_initial = np.vstack([
        normalize(BASELINE),
        X_initial
    ])

    Y_initial = np.array([
        evaluate_physics(x)
        for x in X_initial
    ])

    X = X_initial.copy()
    Y = Y_initial.copy()

    # Fixed scaling for both objectives
    y_min = Y_initial.min(axis=0)
    y_range = np.maximum(
        np.ptp(Y_initial, axis=0),
        1e-8
    )

    # Candidate recipes
    candidate_sampler = qmc.Sobol(
        d=4,
        scramble=True,
        seed=SEED + 1
    )

    candidates = candidate_sampler.random_base2(
        m=12
    )

    # Include all corners of design space
    corners = np.array(
        list(np.ndindex(2, 2, 2, 2)),
        dtype=float
    )

    candidates = np.vstack([
        candidates,
        corners
    ])

    # Prevent repeated evaluations
    available = np.ones(
        len(candidates),
        dtype=bool
    )

    history = []

    print("\n========== BAYESIAN OPTIMIZATION ==========")

    for iteration in range(N_ITERATIONS):

        gp_rate = create_gp()
        gp_nu = create_gp()

        gp_rate.fit(X, Y[:, 0])
        gp_nu.fit(X, Y[:, 1])

        mean_rate, std_rate = gp_rate.predict(
            candidates,
            return_std=True
        )

        mean_nu, std_nu = gp_nu.predict(
            candidates,
            return_std=True
        )

        # Vary objective priorities
        weight = rng.uniform(0.0, 1.0)

        if iteration % 10 == 0:

            weight = 1.0

        elif iteration % 10 == 1:

            weight = 0.0

        # Scalarized predicted objective
        mean = (
            weight
            * (mean_rate - y_min[0])
            / y_range[0]

            - (1.0 - weight)
            * (mean_nu - y_min[1])
            / y_range[1]
        )

        # Uncertainty of scalarized objective
        # Assumes independent GP predictions
        std = np.sqrt(

            (
                weight * std_rate
                / y_range[0]
            )**2

            + (
                (1.0 - weight) * std_nu
                / y_range[1]
            )**2
        )

        observed_score = (
            weight
            * (Y[:, 0] - y_min[0])
            / y_range[0]

            - (1.0 - weight)
            * (Y[:, 1] - y_min[1])
            / y_range[1]
        )

        ei = expected_improvement(
            mean,
            std,
            observed_score.max()
        )

        ei[~available] = -np.inf

        next_index = np.argmax(ei)

        x_next = candidates[next_index]

        available[next_index] = False

        # Evaluate selected recipe
        # using the actual physics simulator
        y_next = evaluate_physics(x_next)

        X = np.vstack([X, x_next])
        Y = np.vstack([Y, y_next])

        history.append({
            "iteration": iteration + 1,
            "weight_rate": weight,
            "new_rate": y_next[0],
            "new_non_uniformity": y_next[1],
            "best_rate": Y[:, 0].max(),
            "best_non_uniformity": Y[:, 1].min(),
            "pareto_solutions":
                pareto_mask(Y).sum()
        })

        if (iteration + 1) % 10 == 0:

            print(
                f"Iteration {iteration+1:3d}/"
                f"{N_ITERATIONS} | "
                f"Best rate: {Y[:,0].max():.2f} | "
                f"Best NU: {Y[:,1].min():.3f}%"
            )

    # ======================================
    # 8. RANDOM SEARCH BASELINE
    # ======================================

    random_indices = rng.choice(
        len(candidates),
        size=N_ITERATIONS,
        replace=False
    )

    X_random = np.vstack([
        X_initial,
        candidates[random_indices]
    ])

    Y_random = np.vstack([
        Y_initial,
        np.array([
            evaluate_physics(x)
            for x in candidates[random_indices]
        ])
    ])

    return (
        X,
        Y,
        X_random,
        Y_random,
        pd.DataFrame(history)
    )


# ==========================================
# 9. CONVERT RESULTS TO DATAFRAME
# ==========================================

def create_dataframe(X, Y):

    df = pd.DataFrame(
        denormalize(X),
        columns=FEATURES
    )

    df["mean_rate"] = Y[:, 0]

    df["non_uniformity"] = Y[:, 1]

    df["mean_depth"] = Y[:, 0] * 5.0

    df["pareto_optimal"] = pareto_mask(Y)

    return df


# ==========================================
# 10. SELECT OPTIMIZED RECIPES
# ==========================================

def select_recipes(df):

    records = []

    def add_recipe(name, row):

        record = row.to_dict()
        record["recipe"] = name

        records.append(record)

    # Maximum etch rate
    add_recipe(
        "Maximum etch rate",
        df.loc[df["mean_rate"].idxmax()]
    )

    # Minimum non-uniformity
    add_recipe(
        "Minimum non-uniformity",
        df.loc[df["non_uniformity"].idxmin()]
    )

    # Find balanced Pareto solution
    pareto = df[df["pareto_optimal"]].copy()

    rate_range = max(
        df["mean_rate"].max()
        - df["mean_rate"].min(),
        1e-8
    )

    nu_range = max(
        df["non_uniformity"].max()
        - df["non_uniformity"].min(),
        1e-8
    )

    rate_distance = (
        df["mean_rate"].max()
        - pareto["mean_rate"]
    ) / rate_range

    nu_distance = (
        pareto["non_uniformity"]
        - df["non_uniformity"].min()
    ) / nu_range

    distance = np.sqrt(
        rate_distance**2 + nu_distance**2
    )

    add_recipe(
        "Balanced recipe",
        pareto.loc[distance.idxmin()]
    )

    # Maximum rate with NU <= 2%
    feasible = df[
        df["non_uniformity"] <= 2.0
    ]

    if not feasible.empty:

        add_recipe(
            "Maximum rate with NU <= 2%",
            feasible.loc[
                feasible["mean_rate"].idxmax()
            ]
        )

    else:

        print(
            "\nNo evaluated recipe achieved "
            "non-uniformity <= 2%."
        )

    return pd.DataFrame(records)


# ==========================================
# 11. VISUALIZATION
# ==========================================

def generate_plots(
    bo_df,
    random_df,
    history,
    recipes
):

    # Pareto frontier comparison
    fig, ax = plt.subplots(figsize=(10, 7))

    ax.scatter(
        random_df["non_uniformity"],
        random_df["mean_rate"],
        alpha=0.35,
        s=25,
        label="Random search"
    )

    ax.scatter(
        bo_df["non_uniformity"],
        bo_df["mean_rate"],
        alpha=0.5,
        s=25,
        label="Bayesian optimization"
    )

    pareto = bo_df[
        bo_df["pareto_optimal"]
    ].sort_values("non_uniformity")

    ax.plot(
        pareto["non_uniformity"],
        pareto["mean_rate"],
        "go-",
        linewidth=2,
        label="Bayesian Pareto frontier"
    )

    random_pareto = random_df[
        random_df["pareto_optimal"]
    ].sort_values("non_uniformity")

    ax.plot(
        random_pareto["non_uniformity"],
        random_pareto["mean_rate"],
        "--",
        linewidth=1.5,
        label="Random Pareto frontier"
    )

    ax.scatter(
        bo_df.iloc[0]["non_uniformity"],
        bo_df.iloc[0]["mean_rate"],
        marker="*",
        s=220,
        color="red",
        label="Baseline recipe"
    )

    ax.set_xlabel("Non-uniformity (%)")

    ax.set_ylabel("Mean Etch Rate (nm/min)")

    ax.set_title(
        "Multi-objective Process Optimization"
    )

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "pareto_frontier.png",
        dpi=300
    )

    plt.close(fig)

    # Optimization convergence
    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    random_best_rate = np.maximum.accumulate(
        random_df["mean_rate"].to_numpy()
    )[N_INITIAL:]

    random_best_nu = np.minimum.accumulate(
        random_df["non_uniformity"].to_numpy()
    )[N_INITIAL:]

    axes[0].plot(
        history["iteration"],
        history["best_rate"],
        label="Bayesian optimization"
    )

    axes[0].plot(
        history["iteration"],
        random_best_rate,
        "--",
        label="Random search"
    )

    axes[0].set_ylabel(
        "Best Etch Rate (nm/min)"
    )

    axes[1].plot(
        history["iteration"],
        history["best_non_uniformity"],
        label="Bayesian optimization"
    )

    axes[1].plot(
        history["iteration"],
        random_best_nu,
        "--",
        label="Random search"
    )

    axes[1].set_ylabel(
        "Best Non-uniformity (%)"
    )

    for ax in axes:

        ax.set_xlabel("Optimization Iteration")
        ax.legend()
        ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "optimization_convergence.png",
        dpi=300
    )

    plt.close(fig)


# ==========================================
# 12. MAIN EXECUTION
# ==========================================

def main():

    X, Y, X_random, Y_random, history = (
        run_optimization()
    )

    bo_df = create_dataframe(X, Y)

    random_df = create_dataframe(
        X_random,
        Y_random
    )

    recipes = select_recipes(bo_df)

    bo_df.to_csv(
        "results/bayesian_optimization.csv",
        index=False
    )

    random_df.to_csv(
        "results/random_optimization.csv",
        index=False
    )

    bo_df[bo_df["pareto_optimal"]].to_csv(
        "results/pareto_frontier.csv",
        index=False
    )

    history.to_csv(
        "results/optimization_history.csv",
        index=False
    )

    recipes.to_csv(
        "results/optimized_recipes.csv",
        index=False
    )

    generate_plots(
        bo_df,
        random_df,
        history,
        recipes
    )

    print("\n========== OPTIMIZED RECIPES ==========")

    columns = [
        "recipe",
        *FEATURES,
        "mean_rate",
        "non_uniformity"
    ]

    print(
        recipes[columns].round(4)
        .to_string(index=False)
    )

    print("\n========== OPTIMIZATION COMPARISON ==========")

    for name, df in [
        ("Bayesian Optimization", bo_df),
        ("Random Search", random_df)
    ]:

        print(f"\n{name}")

        print(f"Evaluations: {len(df)}")

        print(
            f"Maximum rate: "
            f"{df['mean_rate'].max():.4f} nm/min"
        )

        print(
            f"Minimum non-uniformity: "
            f"{df['non_uniformity'].min():.4f}%"
        )

        print(
            f"Pareto solutions: "
            f"{df['pareto_optimal'].sum()}"
        )

    print("\nBayesian optimization completed!")


if __name__ == "__main__":

    main()
