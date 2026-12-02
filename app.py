"""SchemeMatch — Beneficiary Clustering & Intelligent Government Scheme Recommendation (SIH26192)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import config
import preprocessing
import scheme_matcher
from utils import helpers, visualization as viz

st.set_page_config(
    page_title="SchemeMatch | SIH26192 Beneficiary Clustering",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Dark Navy & Blue Government-Tech CSS
st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {config.THEME["bg_primary"]};
        color: {config.THEME["text_primary"]};
    }}
    section[data-testid="stSidebar"] {{
        background-color: {config.THEME["bg_secondary"]};
        border-right: 1px solid {config.THEME["border"]};
    }}
    .metric-card {{
        background: linear-gradient(145deg, {config.THEME["bg_card"]}, {config.THEME["bg_secondary"]});
        border: 1px solid {config.THEME["border"]};
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 10px;
    }}
    .metric-label {{
        color: {config.THEME["text_secondary"]};
        font-size: 0.80rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 4px;
    }}
    .metric-value {{
        color: {config.THEME["text_primary"]};
        font-size: 1.55rem;
        font-weight: 700;
    }}
    .scheme-card {{
        background-color: {config.THEME["bg_card"]};
        border: 1px solid {config.THEME["border"]};
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 14px;
    }}
    .banner-disclaimer {{
        background-color: rgba(59, 130, 246, 0.12);
        border-left: 4px solid {config.THEME["accent_blue"]};
        padding: 10px 14px;
        border-radius: 6px;
        font-size: 0.86rem;
        margin-bottom: 16px;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def render_kpi_card(label: str, value: str) -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    resources = helpers.load_ml_resources()
    pipeline = resources["pipeline"]
    kmeans = resources["kmeans"]
    artifacts = resources["artifacts"]

    df_base: pd.DataFrame = artifacts["df_clustered"]
    profiles_df: pd.DataFrame = artifacts["profiles_df"]
    elbow_df: pd.DataFrame = artifacts["elbow_df"]
    pca_df: pd.DataFrame = artifacts["pca_df"]
    pca_var: list[float] = artifacts["pca_explained_variance"]
    km_metrics: dict = artifacts["kmeans_metrics"]
    experiments_df: pd.DataFrame = artifacts.get("experiments_df", pd.DataFrame())
    corr_matrix: pd.DataFrame = artifacts.get("corr_matrix", pd.DataFrame())

    if "session_applicants" not in st.session_state:
        st.session_state["session_applicants"] = []

    if st.session_state["session_applicants"]:
        df_extra = pd.DataFrame(st.session_state["session_applicants"])
        df_all = pd.concat([df_base, df_extra], ignore_index=True)
    else:
        df_all = df_base

    _, scheme_summary_df = helpers.compute_batch_scheme_summary(df_base)
    any_eligible_count = scheme_summary_df.attrs.get("any_potentially_eligible_applicants", 0)

    # Sidebar Navigation
    with st.sidebar:
        st.markdown("## 🏛️ SchemeMatch")
        st.caption("SIH26192 • Beneficiary Clustering & Scheme Recommendation")
        st.divider()

        page = st.radio(
            "Navigation",
            [
                "Dashboard Overview",
                "Beneficiary Explorer",
                "Add New Applicant",
                "ML Clustering",
                "Cluster Analysis",
                "Scheme Recommendations",
                "Eligibility Checker",
                "Model Evaluation",
                "About the Project",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.info(
            "**Prototype Notice:** Uses 5,000 **SYNTHETIC** records. "
            "Clustering groups core socio-economic profiles (sensitive attributes excluded); "
            "legal eligibility is evaluated separately using rule-based checks."
        )

    st.title("SchemeMatch")
    st.caption("Beneficiary Clustering & Intelligent Government Scheme Recommendation • SIH26192")

    # ------------------------------------------------------------------
    # 1. DASHBOARD OVERVIEW
    # ------------------------------------------------------------------
    if page == "Dashboard Overview":
        st.markdown(
            '<div class="banner-disclaimer">'
            '<strong>Synthetic Prototype Disclosure:</strong> All 5,000 baseline beneficiary records are '
            'synthetically generated for SIH26192 demonstration. Eligibility counts reflect rule-based '
            'screening and require official document verification.'
            "</div>",
            unsafe_allow_html=True,
        )

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            render_kpi_card("Total Applicants", f"{len(df_all):,}")
        with c2:
            render_kpi_card("Identified Clusters", str(km_metrics["n_clusters"]))
        with c3:
            render_kpi_card("Schemes Available", str(len(scheme_matcher.SCHEMES_CATALOG)))
        with c4:
            render_kpi_card("Potentially Eligible*", f"{any_eligible_count:,}")
        with c5:
            render_kpi_card("Avg Annual Income", helpers.format_inr(df_all["Annual_Income"].mean()))

        st.caption("*Applicants matching at least one scheme under initial rule-based screening (baseline 5,000).")

        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(viz.plot_state_distribution(df_all), use_container_width=True)
        with col_b:
            st.plotly_chart(viz.plot_occupation_distribution(df_all), use_container_width=True)

        col_c, col_d = st.columns(2)
        with col_c:
            st.plotly_chart(viz.plot_income_distribution(df_all), use_container_width=True)
        with col_d:
            st.plotly_chart(viz.plot_rural_urban_comparison(df_all), use_container_width=True)

        st.plotly_chart(viz.plot_cluster_sizes(profiles_df), use_container_width=True)

    # ------------------------------------------------------------------
    # 2. BENEFICIARY EXPLORER
    # ------------------------------------------------------------------
    elif page == "Beneficiary Explorer":
        st.subheader("Beneficiary Explorer")

        f1, f2, f3, f4 = st.columns(4)
        with f1:
            search_id = st.text_input("Search by Applicant ID", placeholder="e.g. SYN-SM-00042")
        with f2:
            state_filter = st.multiselect("Filter by State", sorted(df_all["State"].dropna().unique()))
        with f3:
            occ_filter = st.multiselect("Filter by Occupation", sorted(df_all["Occupation"].dropna().unique()))
        with f4:
            seg_filter = st.multiselect("Filter by Segment / Cluster", sorted(df_all["Segment_Name"].dropna().unique()))

        min_inc = int(df_all["Annual_Income"].min(skipna=True))
        max_inc = int(df_all["Annual_Income"].max(skipna=True))
        inc_range = st.slider(
            "Annual Income Range (INR)",
            min_value=min_inc,
            max_value=max_inc,
            value=(min_inc, max_inc),
            step=10_000,
        )

        filtered = df_all.copy()
        if search_id.strip():
            filtered = filtered[filtered["Applicant_ID"].str.contains(search_id.strip(), case=False, na=False)]
        if state_filter:
            filtered = filtered[filtered["State"].isin(state_filter)]
        if occ_filter:
            filtered = filtered[filtered["Occupation"].isin(occ_filter)]
        if seg_filter:
            filtered = filtered[filtered["Segment_Name"].isin(seg_filter)]
        filtered = filtered[
            filtered["Annual_Income"].isna()
            | ((filtered["Annual_Income"] >= inc_range[0]) & (filtered["Annual_Income"] <= inc_range[1]))
        ]

        col_info, col_dl = st.columns([3, 1])
        with col_info:
            st.write(f"Showing **{len(filtered):,}** of **{len(df_all):,}** records.")
        with col_dl:
            st.download_button(
                "Download Filtered CSV",
                data=helpers.df_to_csv_bytes(filtered),
                file_name="schemematch_filtered_beneficiaries.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.dataframe(filtered.head(500), use_container_width=True, height=380)
        if len(filtered) > 500:
            st.caption("Displaying first 500 rows in table; CSV export includes all filtered rows.")

        if not filtered.empty:
            st.markdown("### Individual Applicant Details")
            selected_id = st.selectbox("Select Applicant ID to inspect", filtered["Applicant_ID"].head(200).tolist())
            person = filtered[filtered["Applicant_ID"] == selected_id].iloc[0]

            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Age / Gender", f"{int(person['Age'])} yrs • {person['Gender']}")
            d2.metric("Annual Income", helpers.format_inr(person["Annual_Income"]))
            d3.metric("Location", f"{person['District']}, {person['State']} ({person['Residence_Type']})")
            d4.metric("Assigned Segment", f"C{int(person['Cluster'])}: {person['Segment_Name']}")

            recs = scheme_matcher.evaluate_applicant_all_schemes(person)
            for r in recs:
                st.markdown(
                    f"- **{r['short_name']}**: {helpers.status_badge_html(r['status'])} — {r['explanation']}",
                    unsafe_allow_html=True,
                )

    # ------------------------------------------------------------------
    # 3. ADD NEW APPLICANT
    # ------------------------------------------------------------------
    elif page == "Add New Applicant":
        st.subheader("Add New Applicant & Predict Segment + Eligible Schemes")
        st.write(
            "Submits a new applicant through the **saved feature-engineered pipeline** and **trained K-Means model** "
            "(without retraining), then runs the independent **rule-based eligibility engine**."
        )

        with st.form("new_applicant_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                age = st.number_input("Age (Years)", min_value=18, max_value=95, value=38)
                gender = st.selectbox("Gender", config.GENDERS)
                annual_income = st.number_input("Annual Household Income (INR)", min_value=0, max_value=5_000_000, value=85_000, step=5_000)
                occupation = st.selectbox("Occupation", config.OCCUPATIONS)
                education = st.selectbox("Education", config.EDUCATION_LEVELS)
            with c2:
                family_size = st.number_input("Family Size", min_value=1, max_value=15, value=4)
                state = st.selectbox("State", config.STATES)
                district = st.selectbox("District", config.STATE_DISTRICTS[state])
                residence = st.selectbox("Residence Type (Rural/Urban)", config.RESIDENCE_TYPES)
                disability = st.selectbox("Disability Status", config.DISABILITY_STATUSES)
            with c3:
                land = st.number_input("Land Ownership (Acres)", min_value=0.0, max_value=50.0, value=1.2, step=0.1)
                housing = st.selectbox("Housing Type", config.HOUSING_TYPES)
                employment = st.selectbox("Employment Status", config.EMPLOYMENT_STATUSES)
                monthly_exp = st.number_input("Monthly Expenditure (INR)", min_value=500, max_value=400_000, value=5_500, step=500)
                social = st.selectbox("Social Category", config.SOCIAL_CATEGORIES)

            submitted = st.form_submit_button("Predict Cluster & Check Scheme Eligibility", type="primary")

        if submitted:
            new_id = f"SYN-NEW-{len(st.session_state['session_applicants']) + 1:04d}"
            applicant_dict = {
                "Applicant_ID": new_id,
                "Age": int(age),
                "Gender": gender,
                "Annual_Income": float(annual_income),
                "Occupation": occupation,
                "Education": education,
                "Family_Size": int(family_size),
                "State": state,
                "District": district,
                "Residence_Type": residence,
                "Disability_Status": disability,
                "Land_Ownership": float(land),
                "Housing_Type": housing,
                "Employment_Status": employment,
                "Monthly_Expenditure": float(monthly_exp),
                "Social_Category": social,
            }

            is_valid, errors = preprocessing.validate_applicant_input(applicant_dict)
            if not is_valid:
                for err in errors:
                    st.error(err)
            else:
                X_new = preprocessing.transform_applicant(pipeline, applicant_dict)
                pred_cluster = int(kmeans.predict(X_new)[0])
                seg_row = profiles_df[profiles_df["cluster_id"] == pred_cluster].iloc[0]
                seg_name = seg_row["segment_name"]

                applicant_dict["Cluster"] = pred_cluster
                applicant_dict["Segment_Name"] = seg_name
                st.session_state["session_applicants"].append(applicant_dict)
                st.session_state["last_new_applicant"] = applicant_dict

                st.success(f"Applicant **{new_id}** assigned to **Cluster {pred_cluster}: {seg_name}**")
                st.info(f"**Segment Profile:** {seg_row['description']} ({seg_row['naming_rationale']})")

                recs = scheme_matcher.evaluate_applicant_all_schemes(applicant_dict)
                st.markdown("### Scheme Eligibility Results")
                for r in recs:
                    with st.container():
                        st.markdown(
                            f'<div class="scheme-card">'
                            f'<strong>{r["name"]}</strong> &nbsp; {helpers.status_badge_html(r["status"])}<br/>'
                            f'<span style="color:#94A3B8;font-size:0.85rem;">{r["department"]} • {r["explanation"]}</span>'
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                        with st.expander(f"Details for {r['short_name']}"):
                            st.write("**Matched Conditions:**", r["matched_conditions"] or ["None"])
                            st.write("**Unmatched / Exclusion Conditions:**", r["unmatched_conditions"] or ["None"])
                            st.write("**Needs Verification:**", r["missing_info"])
                            st.markdown(f"[Official Portal]({r['official_url']}) | [myScheme Page]({r['myscheme_url']})")

    # ------------------------------------------------------------------
    # 4. ML CLUSTERING & FEATURE ENGINEERING
    # ------------------------------------------------------------------
    elif page == "ML Clustering":
        st.subheader("Unsupervised ML Clustering & Feature Engineering")
        st.write(
            f"Reduced from **61** raw one-hot dimensions to **{artifacts['feature_count_after_encoding']}** "
            "core socio-economic dimensions by engineering `Log_Annual_Income`, `Per_Capita_Income`, and "
            "`Expenditure_Income_Ratio` (resolving 0.97+ income/expenditure collinearity), weighting one-hot "
            "categoricals (`0.55`), and excluding sensitive/geographic attributes (`Gender`, `Social_Category`, "
            "`Disability_Status`, `State`, `District`) from distance calculations."
        )

        st.plotly_chart(
            viz.plot_pca_clusters(pca_df, df_base, pca_var),
            use_container_width=True,
        )
        st.caption(
            f"Note: PCA reduces {artifacts['feature_count_after_encoding']} dimensions to 2D "
            f"(capturing {(pca_var[0] + pca_var[1]) * 100:.1f}% variance) strictly for visual inspection — "
            "not as proof of cluster quality."
        )

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(viz.plot_income_vs_age(df_base), use_container_width=True)
        with col2:
            st.plotly_chart(viz.plot_cluster_sizes(profiles_df), use_container_width=True)

        st.markdown("### Feature Distribution & Collinearity Analysis")
        fc1, fc2 = st.columns(2)
        with fc1:
            if not corr_matrix.empty:
                st.plotly_chart(viz.plot_correlation_heatmap(corr_matrix), use_container_width=True)
        with fc2:
            feat_choice = st.selectbox("Inspect Feature Distribution by Segment", config.NUMERICAL_FEATURES)
            st.plotly_chart(viz.plot_feature_boxplot(df_base, feat_choice), use_container_width=True)

    # ------------------------------------------------------------------
    # 5. CLUSTER ANALYSIS & FAIRNESS AUDIT
    # ------------------------------------------------------------------
    elif page == "Cluster Analysis":
        st.subheader("Beneficiary Segment Analysis & Naming Rationale")
        st.write("Segment names, summaries, and rationales are generated dynamically from actual cluster statistics.")

        display_cols = [
            "cluster_id", "segment_name", "count", "share_pct",
            "avg_income", "avg_age", "avg_family_size", "avg_land",
            "rural_pct", "top_occupation", "top_education",
            "housing_distribution", "employment_distribution",
        ]
        st.dataframe(profiles_df[display_cols], use_container_width=True)

        st.markdown("### Why Each Cluster Received Its Name")
        for _, row in profiles_df.iterrows():
            st.markdown(
                f"- **Cluster {int(row['cluster_id'])} — {row['segment_name']}** (`n={int(row['count']):,}`): "
                f"{row['naming_rationale']}"
            )

        st.plotly_chart(viz.plot_cluster_comparison(profiles_df), use_container_width=True)

        selected_seg = st.selectbox("Inspect Segment Breakdown", profiles_df["segment_name"].tolist())
        seg_df = df_base[df_base["Segment_Name"] == selected_seg]
        seg_info = profiles_df[profiles_df["segment_name"] == selected_seg].iloc[0]

        st.info(f"**{selected_seg}** ({seg_info['count']:,} applicants, {seg_info['share_pct']}%): {seg_info['description']}")

        c1, c2 = st.columns(2)
        with c1:
            occ_counts = seg_df["Occupation"].value_counts().reset_index()
            occ_counts.columns = ["Occupation", "Count"]
            fig_occ = px.bar(occ_counts, x="Count", y="Occupation", orientation="h", color_discrete_sequence=["#3B82F6"])
            fig_occ.update_layout(
                title="Occupation Distribution in Segment",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,34,64,0.65)",
                font=dict(color="#F1F5F9"),
                height=340,
            )
            st.plotly_chart(fig_occ, use_container_width=True)
        with c2:
            edu_counts = seg_df["Education"].fillna("Missing").value_counts().reset_index()
            edu_counts.columns = ["Education", "Count"]
            fig_edu = px.pie(edu_counts, names="Education", values="Count", hole=0.45)
            fig_edu.update_layout(
                title="Education Distribution in Segment",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#F1F5F9"),
                height=340,
            )
            st.plotly_chart(fig_edu, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            house_counts = seg_df["Housing_Type"].fillna("Missing").value_counts().reset_index()
            house_counts.columns = ["Housing_Type", "Count"]
            fig_house = px.bar(house_counts, x="Housing_Type", y="Count", color="Housing_Type")
            fig_house.update_layout(
                title="Housing Distribution in Segment",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,34,64,0.65)",
                font=dict(color="#F1F5F9"),
                height=320,
                showlegend=False,
            )
            st.plotly_chart(fig_house, use_container_width=True)
        with c4:
            emp_counts = seg_df["Employment_Status"].fillna("Missing").value_counts().reset_index()
            emp_counts.columns = ["Employment_Status", "Count"]
            fig_emp = px.bar(emp_counts, x="Employment_Status", y="Count", color="Employment_Status")
            fig_emp.update_layout(
                title="Employment Distribution in Segment",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,34,64,0.65)",
                font=dict(color="#F1F5F9"),
                height=320,
                showlegend=False,
            )
            st.plotly_chart(fig_emp, use_container_width=True)

        st.markdown("### Post-Hoc Demographic & Fairness Audit (Sensitive Attributes Excluded from Clustering)")
        audit_col = st.selectbox("Audit Sensitive Attribute Across Clusters", ["Gender", "Social_Category", "Disability_Status"])
        st.plotly_chart(viz.plot_fairness_audit(df_base, audit_col), use_container_width=True)

    # ------------------------------------------------------------------
    # 6. SCHEME RECOMMENDATIONS
    # ------------------------------------------------------------------
    elif page == "Scheme Recommendations":
        st.subheader("Personalized Government Scheme Recommendations")
        st.plotly_chart(viz.plot_scheme_eligibility_distribution(scheme_summary_df), use_container_width=True)

        st.markdown("### Inspect Applicant Recommendation Report")
        applicant_ids = df_all["Applicant_ID"].tolist()
        pool = (
            applicant_ids[:200] + applicant_ids[-len(st.session_state["session_applicants"]):]
            if st.session_state["session_applicants"]
            else applicant_ids[:200]
        )
        chosen_id = st.selectbox("Select Applicant ID", pool, index=0)

        person = df_all[df_all["Applicant_ID"] == chosen_id].iloc[0]
        st.write(
            f"**Applicant:** `{chosen_id}` | **Age:** {int(person['Age'])} | **Income:** {helpers.format_inr(person['Annual_Income'])} | "
            f"**Occupation:** {person['Occupation']} | **Residence:** {person['Residence_Type']} | "
            f"**Housing:** {person['Housing_Type']} | **Segment:** {person['Segment_Name']}"
        )

        recs = scheme_matcher.evaluate_applicant_all_schemes(person)
        report_rows = []
        for r in recs:
            report_rows.append(
                {
                    "Applicant_ID": chosen_id,
                    "Scheme": r["name"],
                    "Department": r["department"],
                    "Status": r["status"],
                    "Matched_Conditions": "; ".join(r["matched_conditions"]),
                    "Unmatched_Conditions": "; ".join(r["unmatched_conditions"]),
                    "Missing_Verification": "; ".join(r["missing_info"]),
                    "Official_URL": r["official_url"],
                }
            )
            st.markdown(
                f'<div class="scheme-card">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                f'<strong>{r["name"]}</strong> {helpers.status_badge_html(r["status"])}'
                f"</div>"
                f'<div style="color:#94A3B8;font-size:0.85rem;margin:4px 0 8px 0;">{r["department"]} • {r["objective"]}</div>'
                f'<div style="font-size:0.88rem;"><strong>Matched:</strong> {", ".join(r["matched_conditions"]) or "None"}</div>'
                f'<div style="font-size:0.88rem;"><strong>Unmatched:</strong> {", ".join(r["unmatched_conditions"]) or "None"}</div>'
                f'<div style="font-size:0.88rem;color:#FBBF24;"><strong>Verification Needed:</strong> {", ".join(r["missing_info"])}</div>'
                f'<div style="margin-top:6px;"><a href="{r["official_url"]}" target="_blank">Official Portal</a> • '
                f'<a href="{r["myscheme_url"]}" target="_blank">myScheme</a></div>'
                f"</div>",
                unsafe_allow_html=True,
            )

        report_df = pd.DataFrame(report_rows)
        st.download_button(
            "Download Recommendation Report (CSV)",
            data=helpers.df_to_csv_bytes(report_df),
            file_name=f"schemematch_report_{chosen_id}.csv",
            mime="text/csv",
        )

    # ------------------------------------------------------------------
    # 7. ELIGIBILITY CHECKER
    # ------------------------------------------------------------------
    elif page == "Eligibility Checker":
        st.subheader("Rule-Based Eligibility Checker & Official Scheme Rules")
        st.warning(
            "Legal eligibility is determined **exclusively** by statutory rules below — never by ML cluster assignment."
        )

        with st.expander("Quick Interactive Eligibility Check", expanded=True):
            q1, q2, q3, q4 = st.columns(4)
            q_age = q1.number_input("Age", 18, 95, 62, key="qc_age")
            q_inc = q2.number_input("Annual Income (INR)", 0, 5_000_000, 75_000, step=5_000, key="qc_inc")
            q_res = q3.selectbox("Residence", config.RESIDENCE_TYPES, key="qc_res")
            q_occ = q4.selectbox("Occupation", config.OCCUPATIONS, key="qc_occ")

            q5, q6, q7, q8 = st.columns(4)
            q_land = q5.number_input("Land (Acres)", 0.0, 50.0, 1.0, step=0.1, key="qc_land")
            q_house = q6.selectbox("Housing", config.HOUSING_TYPES, key="qc_house")
            q_emp = q7.selectbox("Employment", config.EMPLOYMENT_STATUSES, key="qc_emp")
            q_dis = q8.selectbox("Disability", config.DISABILITY_STATUSES, key="qc_dis")

            q_gen = st.selectbox("Gender", config.GENDERS, key="qc_gen")

            quick_profile = {
                "Age": q_age,
                "Annual_Income": q_inc,
                "Residence_Type": q_res,
                "Occupation": q_occ,
                "Land_Ownership": q_land,
                "Housing_Type": q_house,
                "Employment_Status": q_emp,
                "Disability_Status": q_dis,
                "Gender": q_gen,
            }
            for r in scheme_matcher.evaluate_applicant_all_schemes(quick_profile):
                st.markdown(
                    f"- **{r['short_name']}**: {helpers.status_badge_html(r['status'])} — {r['explanation']}",
                    unsafe_allow_html=True,
                )

        st.markdown("### Official Scheme Criteria & Illustrative Proxies")
        for s in scheme_matcher.SCHEMES_CATALOG:
            with st.expander(f"{s['name']} ({s['department']})"):
                st.write(f"**Objective:** {s['objective']}")
                st.write(f"**Age Rule:** {s['age_rule']}")
                st.write(f"**Income Rule:** {s['income_rule']}")
                st.write(f"**Household / Occupation Rule:** {s['household_rule']}")
                st.write(f"**Exclusions:** {s['exclusions']}")
                st.info(f"**Illustrative Rule Note:** {s['illustrative_note']}")
                st.markdown(f"[Official Website]({s['official_url']}) | [myScheme Portal]({s['myscheme_url']})")

    # ------------------------------------------------------------------
    # 8. MODEL EVALUATION
    # ------------------------------------------------------------------
    elif page == "Model Evaluation":
        st.subheader("Clustering Model Evaluation & Experimental Comparison")

        e1, e2, e3, e4, e5 = st.columns(5)
        with e1:
            render_kpi_card("Silhouette Score", f"{km_metrics['silhouette_score']:.4f}")
        with e2:
            render_kpi_card("Davies-Bouldin", f"{km_metrics['davies_bouldin_index']:.4f}")
        with e3:
            render_kpi_card("Calinski-Harabasz", f"{km_metrics['calinski_harabasz_score']:.2f}")
        with e4:
            render_kpi_card("Stability (ARI)", f"{km_metrics.get('stability_ari', 0):.4f}")
        with e5:
            render_kpi_card("Clusters (k)", str(km_metrics["n_clusters"]))

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(viz.plot_elbow_curve(elbow_df), use_container_width=True)
        with c2:
            st.plotly_chart(viz.plot_silhouette_by_k(elbow_df), use_container_width=True)

        st.plotly_chart(viz.plot_cluster_comparison(profiles_df), use_container_width=True)

        st.markdown("### Feature Engineering & Algorithm Comparison (Observed Results)")
        if not experiments_df.empty:
            st.dataframe(experiments_df, use_container_width=True)
            st.download_button(
                "Download Experiments Table (CSV)",
                data=helpers.df_to_csv_bytes(experiments_df),
                file_name="schemematch_experiments.csv",
                mime="text/csv",
            )

        kp_metrics = artifacts.get("kprototypes_metrics")
        if kp_metrics:
            st.info(
                f"**{kp_metrics['algorithm']}**: Mixed-data cost = `{kp_metrics['cost']:.2f}` | "
                f"Cluster sizes = `{kp_metrics['cluster_sizes']}`. {kp_metrics['note']}"
            )

        stab_val = artifacts.get("stability_validation")
        if stab_val:
            st.markdown("### Final Pre-Freeze Stability Validation (10 Runs: Subsample vs. 0%-Overlap Disjoint Split)")
            s_std = stab_val["standard_scaler"]
            s_pca = stab_val["pca_90"]
            stab_df = pd.DataFrame([
                {
                    "Model": "Frozen Production: StandardScaler (25 dims, Weighted OHE=0.55)",
                    "80% Subsample ARI (Mean ± SD)": f"{s_std['subsample_80_ari_mean']:.4f} ± {s_std['subsample_80_ari_std']:.4f}",
                    "50/50 Disjoint Split ARI (0% Overlap)": f"{s_std['disjoint_50_ari_mean']:.4f} ± {s_std['disjoint_50_ari_std']:.4f}",
                },
                {
                    "Model": "PCA (90% Variance, 6 dims)",
                    "80% Subsample ARI (Mean ± SD)": f"{s_pca['subsample_80_ari_mean']:.4f} ± {s_pca['subsample_80_ari_std']:.4f}",
                    "50/50 Disjoint Split ARI (0% Overlap)": f"{s_pca['disjoint_50_ari_mean']:.4f} ± {s_pca['disjoint_50_ari_std']:.4f}",
                },
            ])
            st.dataframe(stab_df, use_container_width=True)

        rob_diag = artifacts.get("robust_diagnostic")
        if rob_diag:
            st.info(
                f"**`RobustScaler + log1p` vs. `StandardScaler + log1p`:** With `log1p(Per_Capita_Income, Land_Ownership)`, "
                f"`RobustScaler` avoids the raw 68.5% collapse (`sizes {rob_diag['cluster_sizes']}`, Silhouette "
                f"{rob_diag['silhouette_mean']:.4f} ± {rob_diag['silhouette_std']:.4f}), but `StandardScaler + log1p` "
                f"achieves higher 80% subsample stability (`0.9878 ± 0.0050`) and keeps Agricultural Households at **99.4% rural**."
            )

        st.markdown("### Model Selection Rationale")
        st.write(
            "- **Why Feature Engineering + `log1p` Helped:** Removing sensitive/geographic dimensions (`State`, `Gender`, `Social_Category`, "
            "`Disability_Status`) and collinear `Monthly_Expenditure`, while introducing `Log_Annual_Income`, `Log_Per_Capita_Income`, "
            "`Log_Land_Ownership`, and `Expenditure_Income_Ratio` with balanced one-hot weighting (`0.55`), improved Silhouette from "
            "`0.1490` to `0.2719`, lowered Davies-Bouldin from `2.0394` to `1.2437`, and boosted Calinski-Harabasz from `765.92` to "
            "`1860.46` (`80% ARI = 0.9878 ± 0.0050`; `0%-overlap 50/50 ARI = 0.9351 ± 0.0390`).\n"
            "- **Why $K=5$ Over $K=2$:** Although $K=2$ has a comparable CH score, it lumps 83.6% of applicants into one rural cluster, "
            "whereas $K=5$ cleanly separates Urban Informal, Low-Income Rural, Agricultural (99.4% rural), Elderly Dependents, and Middle-Income.\n"
            "- **Separation of Concerns:** Clustering guides macro beneficiary outreach and discovery; statutory rule-based checks "
            "exclusively determine scheme eligibility."
        )

    # ------------------------------------------------------------------
    # 9. ABOUT THE PROJECT
    # ------------------------------------------------------------------
    elif page == "About the Project":
        st.subheader("About SchemeMatch (SIH26192)")
        st.write(
            "**SchemeMatch** is an intelligent government welfare scheme discovery and beneficiary segmentation "
            "prototype built for **Smart India Hackathon (SIH26192)**."
        )
        st.markdown(
            """
            ### Architecture
            1. **Synthetic Data Generator (`data_generator.py`)**: 5,000 correlated synthetic applicant profiles across 12 Indian states.
            2. **Feature Engineering & Preprocessing (`preprocessing.py`)**: Derives `Log_Annual_Income`, `Per_Capita_Income`, and `Expenditure_Income_Ratio`; excludes sensitive/geographic attributes from clustering; applies `StandardScaler` + weighted `OneHotEncoder`.
            3. **Unsupervised Clustering & Experiments (`clustering.py`, `model.py`)**: K-Means (`k=5`), Elbow/Silhouette/DB/CH/ARI stability analysis, `RobustScaler` & PCA ablations, DBSCAN sweep, K-Prototypes comparison, and post-hoc demographic fairness auditing.
            4. **Rule-Based Eligibility Engine (`scheme_matcher.py`)**: Independent screening for **PM-KISAN**, **PMAY-G**, **PMJJBY**, **PMSBY**, and **NSAP** with official portal links.
            5. **Interactive Dashboard (`app.py`)**: 9-page Streamlit application with Plotly visualizations and CSV exports.

            ### Important Disclosures
            - **Synthetic Data**: No real citizen data is used; all records are synthetic (`SYN-SM-XXXXX`).
            - **Illustrative Rules**: Where statutory checks require external records (Aadhaar KYC, Income Tax returns, BPL ration card, SECC/Awaas+ survey), the system marks them as **Needs additional verification** or uses clearly labeled illustrative proxies.
            - **Official Verification**: Final eligibility must always be verified on official government portals (`myscheme.gov.in`, `pmkisan.gov.in`, `pmayg.nic.in`, `jansuraksha.gov.in`, `nsap.nic.in`).
            """
        )


if __name__ == "__main__":
    main()
