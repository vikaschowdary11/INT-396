"""End-to-end training, feature engineering ablation, & clustering evaluation script."""

from __future__ import annotations

import joblib
import pandas as pd

import clustering
import config
import data_generator
import preprocessing


def run_training_pipeline(
    n_clusters: int = config.DEFAULT_N_CLUSTERS,
    regenerate_data: bool = False,
) -> dict:
    """Execute data loading, engineered preprocessing, K-Means training, experiments, and persistence."""
    if regenerate_data or not config.DATA_PATH.exists():
        df = data_generator.generate_synthetic_dataset(save=True)
    else:
        df = pd.read_csv(config.DATA_PATH, keep_default_na=True)

    pipeline, X_transformed = preprocessing.fit_and_save_pipeline(df)

    elbow_df = clustering.compute_elbow_curve(X_transformed, config.ELBOW_K_RANGE)
    kmeans_model, labels = clustering.train_kmeans(
        X_transformed, n_clusters=n_clusters, save=True
    )

    df_clustered = df.copy()
    df_clustered["Cluster"] = labels

    kmeans_metrics = clustering.evaluate_clustering(X_transformed, labels)
    kmeans_metrics["stability_ari"] = clustering.compute_kmeans_stability(X_transformed, n_clusters)

    from sklearn.decomposition import PCA as _PCA
    X_pca90 = _PCA(n_components=0.90, random_state=config.RANDOM_STATE).fit_transform(X_transformed)
    stability_validation = {
        "standard_scaler": clustering.compute_stability_suite(X_transformed, n_clusters),
        "pca_90": clustering.compute_stability_suite(X_pca90, n_clusters),
    }

    experiments_df = clustering.run_feature_and_scaler_experiments(df, n_clusters=n_clusters)
    dbscan_sweep = clustering.run_dbscan_sweep(X_transformed)
    kproto_metrics = clustering.run_kprototypes_comparison(df, n_clusters=n_clusters)

    pca_df, pca_explained = clustering.compute_pca_projection(X_transformed, labels)
    pca_df["Applicant_ID"] = df["Applicant_ID"].values

    profiles_df = clustering.profile_clusters(df_clustered, cluster_col="Cluster")
    cid_to_name = dict(zip(profiles_df["cluster_id"], profiles_df["segment_name"]))
    df_clustered["Segment_Name"] = df_clustered["Cluster"].map(cid_to_name)

    # Multi-seed reproducibility & RobustScaler cluster-size diagnostic
    from sklearn.cluster import KMeans as _KMeans
    from sklearn.metrics import silhouette_score as _sil
    pipe_rob = preprocessing.build_core_pipeline(scaler_type="robust", cat_weight=0.55)
    X_rob = pipe_rob.fit_transform(df)
    rob_sils = []
    rob_sizes = {}
    for s in [42, 7, 13, 99, 123]:
        lbl_r = _KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=s).fit_predict(X_rob)
        rob_sils.append(float(_sil(X_rob, lbl_r)))
        if s == 42:
            rob_sizes = {int(k): int(v) for k, v in pd.Series(lbl_r).value_counts().sort_index().items()}

    # Numeric correlation matrix for Feature Distribution Analysis
    corr_matrix = df[config.NUMERICAL_FEATURES].corr().round(3)

    artifacts = {
        "n_clusters": n_clusters,
        "elbow_df": elbow_df,
        "kmeans_metrics": kmeans_metrics,
        "experiments_df": experiments_df,
        "dbscan_sweep": dbscan_sweep,
        "kprototypes_metrics": kproto_metrics,
        "robust_diagnostic": {
            "silhouette_mean": float(pd.Series(rob_sils).mean()),
            "silhouette_std": float(pd.Series(rob_sils).std()),
            "cluster_sizes": rob_sizes,
        },
        "stability_validation": stability_validation,
        "pca_df": pca_df,
        "pca_explained_variance": pca_explained,
        "profiles_df": profiles_df,
        "df_clustered": df_clustered,
        "corr_matrix": corr_matrix,
        "feature_count_after_encoding": int(X_transformed.shape[1]),
    }

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, config.MODEL_ARTIFACTS_PATH)
    return artifacts


if __name__ == "__main__":
    print("Running SchemeMatch Research & Training Pipeline...")
    res = run_training_pipeline(n_clusters=config.DEFAULT_N_CLUSTERS, regenerate_data=True)
    km = res["kmeans_metrics"]
    print(f"Dataset size: {len(res['df_clustered']):,} | Selected Encoded Dimensions: {res['feature_count_after_encoding']}")
    print(f"Selected K-Means (k={km['n_clusters']}):")
    print(f"  Silhouette Score:       {km['silhouette_score']:.4f}")
    print(f"  Davies-Bouldin Index:   {km['davies_bouldin_index']:.4f}")
    print(f"  Calinski-Harabasz:      {km['calinski_harabasz_score']:.2f}")
    print(f"  Stability (Mean ARI):   {km['stability_ari']:.4f}")
    print(f"  Cluster sizes:          {km['cluster_sizes']}")
    print("\nFeature & Algorithm Experiments:")
    print(res["experiments_df"][["Experiment", "Dimensions", "Clusters", "Silhouette", "Davies_Bouldin", "Calinski_Harabasz", "Stability_ARI"]].to_string(index=False))
    print("\nDiscovered Beneficiary Segments:")
    for _, row in res["profiles_df"].iterrows():
        print(
            f"  Cluster {row['cluster_id']}: {row['segment_name']} "
            f"(n={row['count']}, Avg Income=₹{row['avg_income']:,.0f}, Rural={row['rural_pct']}%)"
        )
    if res["kprototypes_metrics"]:
        kp = res["kprototypes_metrics"]
        print(f"\nK-Prototypes comparison: cost={kp['cost']:.2f}, sizes={kp['cluster_sizes']}")
