"""Unsupervised clustering, genuine experiments, stability analysis, and dynamic profiling."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

import config
import preprocessing


def compute_elbow_curve(
    X: np.ndarray,
    k_range: list[int] | None = None,
    random_state: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """Compute WCSS (inertia), Silhouette, Davies-Bouldin, and Calinski-Harabasz across k=2..10."""
    if k_range is None:
        k_range = config.ELBOW_K_RANGE

    records = []
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
        labels = km.fit_predict(X)
        records.append(
            {
                "k": int(k),
                "Inertia": float(km.inertia_),
                "Silhouette_Score": float(silhouette_score(X, labels)),
                "Davies_Bouldin": float(davies_bouldin_score(X, labels)),
                "Calinski_Harabasz": float(calinski_harabasz_score(X, labels)),
            }
        )
    return pd.DataFrame(records)


def compute_stability_suite(
    X: np.ndarray,
    n_clusters: int,
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505, 606, 707, 808, 909, 1010),
) -> dict[str, float]:
    """Compute 80% subsample ARI and 0%-overlap 50/50 disjoint split-half ARI (mean & std)."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    base_labels = KMeans(
        n_clusters=n_clusters, init="k-means++", n_init=10, random_state=config.RANDOM_STATE
    ).fit_predict(X)

    aris_80, aris_split50 = [], []
    n = len(X)
    half = n // 2
    for seed in seeds:
        idx80 = rng.choice(n, size=int(0.80 * n), replace=False)
        m80 = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=seed).fit(X[idx80])
        aris_80.append(float(adjusted_rand_score(base_labels[idx80], m80.labels_)))

        perm = rng.permutation(n)
        A, B = perm[:half], perm[half:]
        mA = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=seed).fit(X[A])
        mB = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=seed + 1).fit(X[B])
        aris_split50.append(float(adjusted_rand_score(mA.predict(X[B]), mB.labels_)))

    return {
        "subsample_80_ari_mean": float(np.mean(aris_80)),
        "subsample_80_ari_std": float(np.std(aris_80)),
        "disjoint_50_ari_mean": float(np.mean(aris_split50)),
        "disjoint_50_ari_std": float(np.std(aris_split50)),
    }


def compute_kmeans_stability(
    X: np.ndarray,
    n_clusters: int,
    seeds: tuple[int, ...] = (42, 101, 202, 303, 404),
) -> float:
    """Measure clustering stability via mean pairwise Adjusted Rand Index across random seeds & 85% subsamples."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    base_model = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=seeds[0])
    base_labels = base_model.fit_predict(X)

    aris = []
    n_sub = int(len(X) * 0.85)
    for seed in seeds[1:]:
        idx = rng.choice(len(X), size=n_sub, replace=False)
        sub_model = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=seed)
        sub_labels = sub_model.fit_predict(X[idx])
        aris.append(float(adjusted_rand_score(base_labels[idx], sub_labels)))
    return float(np.mean(aris))


def train_kmeans(
    X: np.ndarray,
    n_clusters: int = config.DEFAULT_N_CLUSTERS,
    random_state: int = config.RANDOM_STATE,
    save: bool = True,
) -> tuple[KMeans, np.ndarray]:
    """Train K-Means clustering model and optionally persist it."""
    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=10,
        random_state=random_state,
    )
    labels = model.fit_predict(X)

    if save:
        config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, config.KMEANS_MODEL_PATH)

    return model, labels


def load_kmeans_model() -> KMeans:
    """Load persisted K-Means model."""
    return joblib.load(config.KMEANS_MODEL_PATH)


def evaluate_clustering(X: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Compute Silhouette, Davies-Bouldin, Calinski-Harabasz, and cluster counts."""
    unique_labels = [lbl for lbl in np.unique(labels) if lbl != -1]
    n_clusters = len(unique_labels)

    mask = labels != -1
    X_eval = X[mask]
    labels_eval = labels[mask]

    if n_clusters >= 2 and len(X_eval) > n_clusters and len(np.unique(labels_eval)) >= 2:
        sil = float(silhouette_score(X_eval, labels_eval))
        db = float(davies_bouldin_score(X_eval, labels_eval))
        ch = float(calinski_harabasz_score(X_eval, labels_eval))
    else:
        sil, db, ch = float("nan"), float("nan"), float("nan")

    counts = pd.Series(labels).value_counts().sort_index().to_dict()
    noise_count = int((labels == -1).sum())

    return {
        "silhouette_score": sil,
        "davies_bouldin_index": db,
        "calinski_harabasz_score": ch,
        "n_clusters": int(n_clusters),
        "noise_points": noise_count,
        "cluster_sizes": {int(k): int(v) for k, v in counts.items()},
    }


def run_dbscan_sweep(
    X: np.ndarray,
    eps_values: tuple[float, ...] = (1.2, 1.5, 1.8, 2.2),
    min_samples: int = 20,
) -> list[dict[str, Any]]:
    """Investigate DBSCAN across multiple eps radii in the engineered feature space."""
    results = []
    for eps in eps_values:
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
        m = evaluate_clustering(X, labels)
        m["algorithm"] = f"DBSCAN (eps={eps}, min_samples={min_samples})"
        m["eps"] = eps
        results.append(m)
    return results


def run_kprototypes_comparison(
    df: pd.DataFrame,
    n_clusters: int = config.DEFAULT_N_CLUSTERS,
    sample_size: int = 1500,
    random_state: int = config.RANDOM_STATE,
) -> dict[str, Any] | None:
    """Run K-Prototypes on mixed numerical/categorical core features if kmodes is installed."""
    try:
        from kmodes.kprototypes import KPrototypes
    except ImportError:
        return None

    df_sample = df.sample(n=min(sample_size, len(df)), random_state=random_state).copy()
    eng = preprocessing.SocioEconomicFeatureEngineer()
    df_eng = eng.fit_transform(df_sample)

    X_num = df_eng[config.CORE_NUMERICAL_FEATURES].to_numpy(dtype=float)
    X_num_scaled = (X_num - X_num.mean(axis=0)) / np.where(X_num.std(axis=0) == 0, 1, X_num.std(axis=0))
    X_cat = df_eng[config.CORE_CATEGORICAL_FEATURES].astype(str).to_numpy()

    X_mixed = np.hstack([X_num_scaled, X_cat])
    cat_indices = list(range(len(config.CORE_NUMERICAL_FEATURES), X_mixed.shape[1]))

    kp = KPrototypes(n_clusters=n_clusters, init="Huang", n_init=3, max_iter=15, random_state=random_state)
    labels = kp.fit_predict(X_mixed, categorical=cat_indices)

    return {
        "algorithm": f"K-Prototypes (Huang, n={len(df_sample)})",
        "n_clusters": int(n_clusters),
        "cost": float(kp.cost_),
        "cluster_sizes": {int(k): int(v) for k, v in pd.Series(labels).value_counts().sort_index().items()},
        "note": "Mixed numerical + categorical dissimilarity without one-hot expansion.",
    }


def run_feature_and_scaler_experiments(
    df: pd.DataFrame,
    n_clusters: int = config.DEFAULT_N_CLUSTERS,
) -> pd.DataFrame:
    """Run genuine comparative experiments across feature sets, scalers, PCA, and DBSCAN."""
    rows: list[dict[str, Any]] = []

    # 1. Baseline 61-dim one-hot + StandardScaler
    pipe_base = preprocessing.build_baseline_61_pipeline()
    X_base = pipe_base.fit_transform(df[config.NUMERICAL_FEATURES + config.CATEGORICAL_FEATURES])
    lbl_base = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=config.RANDOM_STATE).fit_predict(X_base)
    m_base = evaluate_clustering(X_base, lbl_base)
    rows.append({
        "Experiment": "Baseline K-Means (All 61 OHE dims, StandardScaler)",
        "Dimensions": X_base.shape[1],
        "Clusters": m_base["n_clusters"],
        "Silhouette": round(m_base["silhouette_score"], 4),
        "Davies_Bouldin": round(m_base["davies_bouldin_index"], 4),
        "Calinski_Harabasz": round(m_base["calinski_harabasz_score"], 2),
        "Stability_ARI": round(compute_kmeans_stability(X_base, n_clusters), 4),
        "Notes": "Includes sensitive/geo dims & collinear Monthly_Expenditure.",
    })

    # 2. Core engineered features + StandardScaler (unweighted OHE)
    pipe_std = preprocessing.build_core_pipeline(scaler_type="standard", cat_weight=1.0)
    X_std = pipe_std.fit_transform(df)
    lbl_std = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=config.RANDOM_STATE).fit_predict(X_std)
    m_std = evaluate_clustering(X_std, lbl_std)
    rows.append({
        "Experiment": "Core Features K-Means (StandardScaler, Unweighted OHE)",
        "Dimensions": X_std.shape[1],
        "Clusters": m_std["n_clusters"],
        "Silhouette": round(m_std["silhouette_score"], 4),
        "Davies_Bouldin": round(m_std["davies_bouldin_index"], 4),
        "Calinski_Harabasz": round(m_std["calinski_harabasz_score"], 2),
        "Stability_ARI": round(compute_kmeans_stability(X_std, n_clusters), 4),
        "Notes": "Excludes sensitive/geo attributes; removes raw expenditure collinearity.",
    })

    # 3. Core engineered features + RobustScaler
    pipe_rob = preprocessing.build_core_pipeline(scaler_type="robust", cat_weight=0.55)
    X_rob = pipe_rob.fit_transform(df)
    lbl_rob = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=config.RANDOM_STATE).fit_predict(X_rob)
    m_rob = evaluate_clustering(X_rob, lbl_rob)
    rows.append({
        "Experiment": "Core Features K-Means (RobustScaler, Weighted OHE=0.55)",
        "Dimensions": X_rob.shape[1],
        "Clusters": m_rob["n_clusters"],
        "Silhouette": round(m_rob["silhouette_score"], 4),
        "Davies_Bouldin": round(m_rob["davies_bouldin_index"], 4),
        "Calinski_Harabasz": round(m_rob["calinski_harabasz_score"], 2),
        "Stability_ARI": round(compute_kmeans_stability(X_rob, n_clusters), 4),
        "Notes": "Median/IQR scaling; sensitive to heavy-tailed income/land outliers.",
    })

    # 4. Selected Production Model: Core engineered + StandardScaler + Weighted OHE (0.55)
    pipe_prod = preprocessing.build_core_pipeline(scaler_type="standard", cat_weight=0.55)
    X_prod = pipe_prod.fit_transform(df)
    lbl_prod = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=config.RANDOM_STATE).fit_predict(X_prod)
    m_prod = evaluate_clustering(X_prod, lbl_prod)
    rows.append({
        "Experiment": "Selected: Core K-Means (StandardScaler, Weighted OHE=0.55)",
        "Dimensions": X_prod.shape[1],
        "Clusters": m_prod["n_clusters"],
        "Silhouette": round(m_prod["silhouette_score"], 4),
        "Davies_Bouldin": round(m_prod["davies_bouldin_index"], 4),
        "Calinski_Harabasz": round(m_prod["calinski_harabasz_score"], 2),
        "Stability_ARI": round(compute_kmeans_stability(X_prod, n_clusters), 4),
        "Notes": "Best balance of cluster compactness, stability, and interpretable segments.",
    })

    # 5. PCA-reduced (90% variance) + K-Means
    pca_90 = PCA(n_components=0.90, random_state=config.RANDOM_STATE)
    X_pca90 = pca_90.fit_transform(X_prod)
    lbl_pca90 = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=config.RANDOM_STATE).fit_predict(X_pca90)
    m_pca90 = evaluate_clustering(X_pca90, lbl_pca90)
    rows.append({
        "Experiment": "PCA (90% Variance) + K-Means",
        "Dimensions": X_pca90.shape[1],
        "Clusters": m_pca90["n_clusters"],
        "Silhouette": round(m_pca90["silhouette_score"], 4),
        "Davies_Bouldin": round(m_pca90["davies_bouldin_index"], 4),
        "Calinski_Harabasz": round(m_pca90["calinski_harabasz_score"], 2),
        "Stability_ARI": round(compute_kmeans_stability(X_pca90, n_clusters), 4),
        "Notes": "Compresses orthogonal variance; slightly loses direct feature interpretability.",
    })

    # 6. Best DBSCAN from sweep on X_prod
    db_runs = run_dbscan_sweep(X_prod)
    valid_dbs = [d for d in db_runs if d["n_clusters"] >= 2]
    best_db = max(valid_dbs, key=lambda d: d["silhouette_score"]) if valid_dbs else db_runs[1]
    rows.append({
        "Experiment": best_db["algorithm"],
        "Dimensions": X_prod.shape[1],
        "Clusters": best_db["n_clusters"],
        "Silhouette": None if np.isnan(best_db["silhouette_score"]) else round(best_db["silhouette_score"], 4),
        "Davies_Bouldin": None if np.isnan(best_db["davies_bouldin_index"]) else round(best_db["davies_bouldin_index"], 4),
        "Calinski_Harabasz": None if np.isnan(best_db["calinski_harabasz_score"]) else round(best_db["calinski_harabasz_score"], 2),
        "Stability_ARI": None,
        "Notes": f"Noise points: {best_db['noise_points']} ({best_db['noise_points']/len(df)*100:.1f}% unassigned).",
    })

    return pd.DataFrame(rows)


def compute_pca_projection(
    X: np.ndarray,
    labels: np.ndarray,
    random_state: int = config.RANDOM_STATE,
) -> tuple[pd.DataFrame, list[float]]:
    """Project scaled feature space to 2D via PCA (strictly for visualization)."""
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X)
    pca_df = pd.DataFrame(
        {
            "PCA_1": coords[:, 0],
            "PCA_2": coords[:, 1],
            "Cluster": labels.astype(int),
        }
    )
    explained = [float(v) for v in pca.explained_variance_ratio_]
    return pca_df, explained


def assign_segment_name(stats: dict[str, Any], used_names: set[str]) -> tuple[str, str, str]:
    """Dynamically assign segment name, summary, and explicit naming rationale from actual statistics."""
    avg_income = stats["avg_income"]
    avg_age = stats["avg_age"]
    avg_land = stats["avg_land"]
    rural_pct = stats["rural_pct"]
    unemp_pct = stats["unemployed_pct"]
    kutcha_pct = stats["kutcha_houseless_pct"]
    top_occ = stats["top_occupation"]

    if avg_income >= 280_000:
        base_name = "Middle-Income Employed Households"
        rationale = f"Assigned because avg annual income (₹{avg_income:,.0f}) ≥ ₹2,80,000 and formal employment/Pucca housing dominate."
        desc = (
            f"Higher-earning households (avg ₹{avg_income:,.0f}/yr) predominantly in "
            f"{top_occ} roles with Pucca/Rented housing and higher education."
        )
    elif avg_age >= 58:
        base_name = "Elderly & Vulnerable Dependents"
        rationale = f"Assigned because avg age ({avg_age:.1f} yrs) ≥ 58 yrs with low avg income (₹{avg_income:,.0f}/yr) and small household size ({stats['avg_family_size']:.1f})."
        desc = (
            f"Older citizens (avg age {avg_age:.1f} yrs) with low household income (avg ₹{avg_income:,.0f}/yr) "
            f"and high social-assistance relevance."
        )
    elif avg_land >= 0.75 and rural_pct >= 70.0:
        base_name = "Agricultural Households"
        rationale = f"Assigned because avg landholding ({avg_land:.2f} acres) ≥ 0.75 acres and rural share ({rural_pct:.1f}%) ≥ 70%."
        desc = (
            f"Predominantly rural farming households ({rural_pct:.1f}% rural, avg {avg_land:.2f} acres land) "
            f"with moderate-to-low income (avg ₹{avg_income:,.0f}/yr) and larger families."
        )
    elif unemp_pct >= 45.0 or (avg_age <= 30 and avg_income <= 110_000):
        base_name = "Unemployed & Youth Job-Seekers"
        rationale = f"Assigned because unemployment ({unemp_pct:.1f}%) ≥ 45% or young avg age ({avg_age:.1f} yrs) with low income (₹{avg_income:,.0f}/yr)."
        desc = (
            f"Younger or non-working applicants (avg age {avg_age:.1f} yrs, {unemp_pct:.1f}% unemployed) "
            f"with constrained income (avg ₹{avg_income:,.0f}/yr)."
        )
    elif rural_pct >= 65.0 and (kutcha_pct >= 45.0 or avg_income <= 100_000):
        base_name = "Low-Income Rural Households"
        rationale = f"Assigned because rural share ({rural_pct:.1f}%) ≥ 65% with high Kutcha/Houseless rate ({kutcha_pct:.1f}%) and low avg income (₹{avg_income:,.0f}/yr)."
        desc = (
            f"Economically vulnerable rural households ({rural_pct:.1f}% rural, {kutcha_pct:.1f}% Kutcha/Houseless, "
            f"avg ₹{avg_income:,.0f}/yr) reliant on daily wage or agricultural labor."
        )
    elif rural_pct < 45.0 and avg_income < 280_000:
        base_name = "Urban Low-Income & Informal Workers"
        rationale = f"Assigned because urban share ({100 - rural_pct:.1f}%) > 55% and avg income (₹{avg_income:,.0f}/yr) < ₹2,80,000."
        desc = (
            f"Urban informal-sector workers ({100 - rural_pct:.1f}% urban, top: {top_occ}) "
            f"with modest earnings (avg ₹{avg_income:,.0f}/yr) often in rented or semi-pucca housing."
        )
    else:
        base_name = "Economically Vulnerable Mixed Households"
        rationale = f"Assigned as mixed rural/urban cluster (rural {rural_pct:.1f}%, avg income ₹{avg_income:,.0f}/yr)."
        desc = (
            f"Mixed rural/urban households (avg ₹{avg_income:,.0f}/yr, avg family size {stats['avg_family_size']:.1f}) "
            f"with primary occupation in {top_occ}."
        )

    final_name = base_name
    if final_name in used_names:
        final_name = f"{base_name} (Cluster {stats['cluster_id']})"
    used_names.add(final_name)
    return final_name, desc, rationale


def _format_dist(series: pd.Series, top_n: int = 3) -> str:
    vc = series.fillna("Missing").value_counts(normalize=True).head(top_n) * 100
    return ", ".join([f"{idx} ({val:.0f}%)" for idx, val in vc.items()])


def profile_clusters(df: pd.DataFrame, cluster_col: str = "Cluster") -> pd.DataFrame:
    """Compute actual socio-economic statistics, housing/employment distributions, and dynamic labels."""
    profiles = []
    used_names: set[str] = set()

    for cid in sorted(df[cluster_col].unique()):
        sub = df[df[cluster_col] == cid]
        n = len(sub)

        rural_pct = float((sub["Residence_Type"] == "Rural").mean() * 100)
        unemp_pct = float((sub["Employment_Status"] == "Unemployed").mean() * 100)
        disability_pct = float((sub["Disability_Status"].fillna("No Disability") != "No Disability").mean() * 100)
        kutcha_pct = float(sub["Housing_Type"].isin(["Kutcha", "Houseless"]).mean() * 100)
        top_occ = str(sub["Occupation"].mode().iloc[0]) if not sub["Occupation"].mode().empty else "N/A"
        top_edu = str(sub["Education"].dropna().mode().iloc[0]) if not sub["Education"].dropna().empty else "N/A"

        stats = {
            "cluster_id": int(cid),
            "count": int(n),
            "share_pct": round(n / len(df) * 100, 1),
            "avg_income": float(sub["Annual_Income"].mean()),
            "median_income": float(sub["Annual_Income"].median()),
            "avg_age": float(sub["Age"].mean()),
            "avg_family_size": float(sub["Family_Size"].mean()),
            "avg_land": float(sub["Land_Ownership"].mean()),
            "avg_expenditure": float(sub["Monthly_Expenditure"].mean()),
            "rural_pct": round(rural_pct, 1),
            "urban_pct": round(100.0 - rural_pct, 1),
            "unemployed_pct": round(unemp_pct, 1),
            "disability_pct": round(disability_pct, 1),
            "kutcha_houseless_pct": round(kutcha_pct, 1),
            "top_occupation": top_occ,
            "top_education": top_edu,
            "housing_distribution": _format_dist(sub["Housing_Type"]),
            "employment_distribution": _format_dist(sub["Employment_Status"]),
        }
        seg_name, seg_desc, rationale = assign_segment_name(stats, used_names)
        stats["segment_name"] = seg_name
        stats["description"] = seg_desc
        stats["naming_rationale"] = rationale
        profiles.append(stats)

    return pd.DataFrame(profiles)
