from pathlib import Path
import re
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Skill Dynamics & Compensation in the Tech Job Market", page_icon="🛠️", layout="wide")

# Theme-aware styling for metric cards
st.markdown(
    """
    <style>
    [data-testid="stHeaderActionElements"] { display: none; }
    div[data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        color: var(--text-color);
        border: 1px solid color-mix(in srgb, var(--text-color) 15%, transparent);
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
    }
    div[data-testid="stMetric"] * {
        color: var(--text-color);
    }
    [data-testid="stMetricDelta"] svg {
        display: none;
    }
    [data-testid="stMetricDelta"] {
        width: fit-content;
        border-radius: 999px;
        padding: 3px 9px;
        margin-top: 4px;
        background: color-mix(in srgb, var(--text-color) 10%, transparent);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PALETTE = px.colors.sequential.Plasma
COLORS = {"Community 1": "#0d0887", "Community 2": "#7201a8", "Community 3": "#bd3786"}
SPECIAL_NAMES = {
    "python": "Python", "sql": "SQL", "r": "R", "go": "Go", "c++": "C++", "c#": "C#",
    "aws": "AWS", "gcp": "GCP", "ci/cd": "CI/CD", "llm / genai": "LLM / GenAI",
    "tensorflow": "TensorFlow", "power bi": "Power BI", "pytorch": "PyTorch",
    "numpy": "NumPy", "javascript": "JavaScript", "typescript": "TypeScript",
    "postgresql": "PostgreSQL", "mysql": "MySQL", "mongodb": "MongoDB",
    "bigquery": "BigQuery", "scikit-learn": "Scikit-Learn", "nlp": "NLP",
    "java": "Java", "rust" : "Rust", "scala": "Scala", "bash/shell": "Bash/Shell",
    "keras": "Keras",  "pandas" : "Pandas", "apache spark": "Apache Spark", 
    "hadoop" : "Hadoop","airflow" : "Airflow", "databricks":"Databricks", 
    "langchain": "LangChain", "hugging face":"Hugging Face", "computer vision":"Computer Vision", 
    "azure":"Azure", "docker":"Docker", "kubernetes": "Kubernetes", "terraform":"Terraform",
    "linux":"Linux", "git":"Git", 
    "redis" : "Redis", "snowflake":"Snowflake", "redshift": "Redshift",
    "tableau": "Tableau", "looker": "Looker"
}

clean_label = lambda s: SPECIAL_NAMES.get(str(s).strip().lower(), str(s).strip().title())
to_col = lambda s: "skill_" + re.sub(r"[^a-z0-9]+", "_", {"c++": "cpp", "c#": "csharp"}.get(str(s).strip().lower(), str(s).strip().lower())).strip("_")


def show_fig(fig, height: int = 400, r: int = 10, **layout_kwargs):
    fig.update_layout(height=height, margin=dict(t=10, b=10, l=10, r=r), **layout_kwargs)
    st.plotly_chart(fig, use_container_width=True)


@st.cache_data
def load_data():
    project_root = Path(__file__).resolve().parent
    d2 = project_root / "Datasets"
    d3 = project_root / "salary_model_results" / "regression"
    d4 = project_root / "graph_analysis_results"

    required_files = {
        "combined postings": d2 / "final_combined_data_tech_only.csv",
        "clean skills": d2 / "job_skills_clean.csv",
        "skill frequency": d2 / "skill_frequency_stats.csv",
        "seniority demand": d2 / "skill_by_seniority.csv",
        "work mode demand": d2 / "skill_by_workmode.csv",
        "salary sample": d3 / "salary_analysis_sample.csv",
        "salary coefficients": d3 / "salary_coefficients.csv",
        "centrality": d4 / "centrality_results.csv",
        "network edges": d4 / "network_edges.csv",
        "community summary": d4 / "community_summary.csv",
        "node layout": d4 / "node_layout.csv",
    }

    missing = [str(path) for path in required_files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required project files:\n- " + "\n- ".join(missing)
        )

    combined = pd.read_csv(required_files["combined postings"])
    skills_clean = pd.read_csv(required_files["clean skills"])
    freq = pd.read_csv(required_files["skill frequency"])
    by_seniority = pd.read_csv(required_files["seniority demand"])
    by_workmode = pd.read_csv(required_files["work mode demand"])
    sal_df = pd.read_csv(required_files["salary sample"])
    sal_coef = pd.read_csv(required_files["salary coefficients"]).drop(columns=["skill"], errors="ignore")
    centrality = pd.read_csv(required_files["centrality"])
    edges = pd.read_csv(required_files["network edges"])
    comm_df = pd.read_csv(required_files["community summary"])
    layout = pd.read_csv(required_files["node layout"])

    for df in [freq, by_seniority, by_workmode, centrality]:
        df["skill_id"] = df["skill"].astype(str).str.strip().str.lower()
        df["skill_label"] = df["skill_id"].map(clean_label)

    freq["skill_col"] = freq["skill_id"].map(to_col)
    for col in ["skill_1", "skill_2"]:
        edges[col] = edges[col].astype(str).str.strip().str.lower()
        edges[f"label_{col[-1]}"] = edges[col].map(clean_label)

    layout["skill"] = layout["skill"].astype(str).str.strip().str.lower()
    layout = layout.rename(columns={"skill": "skill_id", "skill_label": "layout_skill_label"})

    cent_cols = [c for c in ["skill_id", "degree", "weighted_degree", "pagerank", "betweenness", "community_id", "community_label"] if c in centrality.columns]
    master = freq.merge(sal_coef, on="skill_col", how="left", suffixes=("_full", "_sal"))
    master = master.merge(centrality[cent_cols], on="skill_id", how="left")
    master = master.merge(layout[["skill_id", "x", "y"]], on="skill_id", how="left")

    master[["x", "y"]] = master[["x", "y"]].fillna(0.0)

    return combined, skills_clean, freq, by_seniority, by_workmode, sal_df, comm_df, master, edges


combined_df, skills_clean_df, freq_df, by_seniority_df, by_workmode_df, sal_df, comm_df, master, edges = load_data()

st.title("🛠️ Skill Dynamics & Compensation in the Tech Job Market")
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Full Market Overview", "2. Salary Boost Simulator", "3. Skill & Role Filter",
    "4. Compensation Drivers & Pairs", "5. Skill Network & Communities",
])

# Tab 1: Market Overview
with tab1:
    top_k = st.slider("Top Skills to Show", 10, len(freq_df), 20, width=400)
    n_matched = combined_df["job_uid"].isin(set(skills_clean_df["job_uid"])).sum()

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(
        "Total Postings",
        f"{len(combined_df):,}",
        delta=f"{100*n_matched/len(combined_df):.1f}% with validated skills",
        delta_color="off",
    )
    for col, mode in zip([m2, m3, m4], ["Remote", "Onsite", "Hybrid"]):
        mask = combined_df["work_mode"] == mode
        col.metric(
            mode,
            f"{100*mask.mean():.1f}%",
            delta=f"{mask.sum():,} jobs",
            delta_color="off",
        )
    m5.metric(
        "Clean USD Listings",
        f"{len(sal_df):,}",
        delta=f"Median ${sal_df['annual_salary'].median():,.0f}",
        delta_color="off",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Work Mode Split")
        wm = combined_df["work_mode"].value_counts().reset_index()
        show_fig(px.pie(wm, names="work_mode", values="count", hole=0.2, color_discrete_sequence=PALETTE), height=300)

    with c2:
        st.subheader("Seniority Breakdown")
        sen = combined_df["level"].value_counts().reindex(["Intern", "Entry", "Mid", "Senior", "Lead+"]).dropna().reset_index()
        fig = px.bar(sen, x="level", y="count", text="count", color="level", color_discrete_sequence=PALETTE)
        fig.update_traces(textposition="outside")
        show_fig(fig, height=300, showlegend=False)

    with c3:
        st.subheader("Role Categories Split")
        rc = sal_df["role_category"].value_counts().reset_index()
        fig = px.bar(rc.iloc[::-1], x="count", y="role_category", orientation="h", text="count", color_discrete_sequence=PALETTE)
        fig.update_traces(textposition="inside")
        show_fig(fig, height=300, r=25)

    r1, r2 = st.columns([1.15, 1])
    with r1:
        st.subheader(f"Top {top_k} Demanded Skills")
        sk_df = freq_df.sort_values("demand_pct", ascending=False).head(top_k).iloc[::-1]
        fig = px.bar(sk_df, x="demand_pct", y="skill_label", orientation="h", text="job_count", color_discrete_sequence=PALETTE)
        fig.update_traces(texttemplate="%{x:.1f}% (%{text:,})", textposition="inside")
        show_fig(fig, height=500, r=40, xaxis_title="Share of Postings (%)", yaxis_title="")

    with r2:
        st.subheader("Demand Heatmap")
        seg_pick = st.radio("Divided By", ["Seniority", "Work Mode"], horizontal=True)
        top12 = freq_df.sort_values("demand_pct", ascending=False).head(12)["skill_label"].tolist()
        if seg_pick == "Seniority":
            piv = by_seniority_df[by_seniority_df["level"] != "Intern"].pivot(index="skill_label", columns="level", values="demand_pct")
            piv = piv[[c for c in ["Entry", "Mid", "Senior", "Lead+"] if c in piv.columns]]
        else:
            piv = by_workmode_df.pivot(index="skill_label", columns="work_mode", values="demand_pct")
        show_fig(px.imshow(piv.reindex(top12), text_auto=".1f", color_continuous_scale="Purples", aspect="auto"), height=380)

# Tab 2: Salary Boost Simulator
with tab2:
    s1, s2, s3, s4, s5 = st.columns([1.2, 1, 1, 1, 1.8])
    sim_role = s1.selectbox("Target Role", sorted(sal_df["role_category"].unique()))
    sim_level = s2.selectbox("Seniority", ["Entry", "Mid", "Senior", "Lead+"], index=2)
    sim_mode = s3.selectbox("Work Mode", sorted(sal_df["work_mode"].unique()))
    sim_source = s4.selectbox("Source", ["All Sources", "Himalayas", "Muse"])

    if "known_skills" not in st.session_state:
        st.session_state.known_skills = ["Python", "SQL"]

    known_skills = s5.multiselect(
        "Skills You Already Know",
        sorted(master["skill_label"].unique()),
        key="known_skills",
    )

    st.caption("The baseline is the median salary among similar peer postings. Skill estimates are controlled regression associations, not guaranteed individual salary gains.")

    if sim_source == "All Sources":
        base_pool = sal_df
    elif "source" in sal_df.columns:
        base_pool = sal_df[sal_df["source"].str.lower() == sim_source.lower()]
    else:
        src_uids = set(combined_df.loc[combined_df["source"].str.lower() == sim_source.lower(), "job_uid"])
        base_pool = sal_df[sal_df["job_uid"].isin(src_uids)]

    peers = base_pool[(base_pool["role_category"] == sim_role) & (base_pool["level"] == sim_level) & (base_pool["work_mode"] == sim_mode)]
    filter_note = f"{len(peers)} matching peer jobs ({sim_source})"
    if len(peers) < 5 and sim_source != "All Sources":
        peers = sal_df[(sal_df["role_category"] == sim_role) & (sal_df["level"] == sim_level) & (sal_df["work_mode"] == sim_mode)]
        filter_note = f"{len(peers)} peers (All Sources — sparse {sim_source}, {sim_mode} sample)"

    if len(peers) < 5:
        peers = sal_df[(sal_df["role_category"] == sim_role) & (sal_df["level"] == sim_level)]
        filter_note = f"{len(peers)} peers (All Sources & work modes — sparse {sim_mode} sample)"

    if peers.empty:
        peers = sal_df[sal_df["role_category"] == sim_role]
        filter_note = f"{len(peers)} peers (All Sources, levels & work modes)"

    base_salary = float(peers["annual_salary"].median()) if not peers.empty else float(sal_df["annual_salary"].median())

    known_ids = set(master.loc[master["skill_label"].isin(known_skills), "skill_id"])
    cands = master[~master["skill_label"].isin(known_skills)].dropna(subset=["adjusted_assoc_pct"]).copy()
    cands["stack_fit"] = [
        float(edges.loc[((edges["skill_1"] == cid) & edges["skill_2"].isin(known_ids)) | ((edges["skill_2"] == cid) & edges["skill_1"].isin(known_ids)), "jaccard"].mean())
        if known_ids else 0.0
        for cid in cands["skill_id"]
    ]
    cands["stack_fit"] = cands["stack_fit"].fillna(0.0)
    cands["dollar_boost"] = base_salary * (cands["adjusted_assoc_pct"] / 100.0)

    if st.checkbox("Show only statistically significant pay drivers (p < 0.05)", value=True):
        cands = cands[cands["significant_5pct"]]
    cands = cands.sort_values("adjusted_assoc_pct", ascending=False)

    b1, b2, b3 = st.columns(3)
    b1.metric("Current Peer Baseline", f"${base_salary:,.0f}", delta=filter_note, delta_color="off")
    if not cands.empty:
        top_pay = cands.iloc[0]
        top_fit = cands.sort_values(["stack_fit", "adjusted_assoc_pct"], ascending=False).iloc[0]
        b2.metric(
            "Highest Salary Booster",
            top_pay["skill_label"],
            delta=f"+${top_pay['dollar_boost']:,.0f}/yr (+{top_pay['adjusted_assoc_pct']:.1f}%)",
            delta_color="off",
        )
        b3.metric(
            "Best Natural Stack Fit",
            top_fit["skill_label"],
            delta=f"Jaccard {top_fit['stack_fit']:.2f} | +${top_fit['dollar_boost']:,.0f}/yr",
            delta_color="off",
        )

    g1, g2 = st.columns(2)
    with g1:
        st.subheader("Estimated Annual Salary Boost ($)")
        fig = px.bar(cands.head(15).iloc[::-1], x="dollar_boost", y="skill_label", orientation="h", text="adjusted_assoc_pct")
        fig.update_traces(texttemplate="+$%{x:,.0f} (%{text:+.1f}%)", textposition="inside", marker_color="#9c179e")
        show_fig(fig, height=450, r=65, xaxis_title="Estimated Gain (USD)", yaxis_title="")

    with g2:
        st.subheader("Pay Lift vs. Compatibility with Your Stack")
        fig = px.scatter(
            cands, x="stack_fit", y="adjusted_assoc_pct", size="demand_pct_full",
            color="community_label", text="skill_label", color_discrete_map=COLORS,
            labels={"stack_fit": "Compatibility with Your Stack", "adjusted_assoc_pct": "Controlled Salary Lift (%)",
                    "demand_pct_full":"Demand Percentage", "skill_label":"Skill"},
            hover_data={"demand_pct_full":":.2f", "stack_fit":":.2f"})
        fig.add_hline(y=0, line_dash="dash", line_color="#94a3b8")
        fig.update_traces(textposition="top center")
        show_fig(fig, height=450)

# Tab 3: Custom Condition & Multi-Skill Filter
with tab3:
    f1, f2, f3 = st.columns(3)
    f_roles = f1.multiselect(
        "Role",
        sorted(sal_df["role_category"].unique()),
        default=sorted(sal_df["role_category"].unique()),
        key="filter_roles",
    )
    f_levels = f2.multiselect(
        "Level",
        ["Entry", "Mid", "Senior", "Lead+"],
        default=["Entry", "Mid", "Senior", "Lead+"],
        key="filter_levels",
    )
    f_modes = f3.multiselect(
        "Work Mode",
        sorted(sal_df["work_mode"].unique()),
        default=sorted(sal_df["work_mode"].unique()),
        key="filter_modes",
    )

    sk1, sk2 = st.columns([3, 1])
    req_skills = sk1.multiselect("Required Technical Skills", sorted(master["skill_label"].unique()), key="filter_skills")
    logic = sk2.radio("Match Mode", ["ALL (AND)", "ANY (OR)"], horizontal=True, key="filter_logic")

    sub = sal_df[sal_df["role_category"].isin(f_roles) & sal_df["level"].isin(f_levels) & sal_df["work_mode"].isin(f_modes)]
    if req_skills:
        cols = [to_col(s) for s in req_skills if to_col(s) in sub.columns]
        sub = sub[sub[cols].sum(axis=1) == len(cols)] if "ALL" in logic else sub[sub[cols].sum(axis=1) >= 1]

    if sub.empty:
        st.warning("No matching jobs found. Try broadening your filters.")
    else:
        k1, k2, k3 = st.columns(3)
        k1.metric("Matching Postings", f"{len(sub):,}")
        k2.metric("Median Salary", f"${sub['annual_salary'].median():,.0f}")
        k3.metric("IQR (25th–75th)", f"${sub['annual_salary'].quantile(0.25):,.0f} – ${sub['annual_salary'].quantile(0.75):,.0f}")

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Salary Distribution")
            show_fig(px.histogram(sub, x="annual_salary", color="level", nbins=30, marginal="box",
                                  labels={"count": "Count", "annual_salary":"Annual Salary"}), height=400)

        with c2:
            st.subheader("Top Companion Skills in Filtered Jobs")
            comp = [
                {"Skill": r.skill_label, "Jobs": int(sub[r.skill_col].sum()), "Share (%)": round(100 * sub[r.skill_col].mean(), 1)}
                for r in master.itertuples(index=False)
                if r.skill_label not in req_skills and r.skill_col in sub.columns and sub[r.skill_col].sum() > 0]
            comp_df = pd.DataFrame(comp).sort_values("Jobs", ascending=False).head(15).iloc[::-1]
            fig = px.bar(comp_df, x="Share (%)", y="Skill", orientation="h", text="Jobs")
            fig.update_traces(texttemplate="%{x:.1f}% (%{text})", textposition="inside", textfont_color="black")
            show_fig(fig, height=400, r=40)

# Tab 4: Regression Drivers & Pairs
with tab4:
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.subheader("Demand vs. Salary Lift Quadrant")
        fig = px.scatter(
            master.dropna(subset=["adjusted_assoc_pct"]), x="demand_pct_full", y="adjusted_assoc_pct", size="pagerank",
            color="community_label", text="skill_label", color_discrete_map=COLORS,
            labels={"demand_pct_full": "Market Demand (%)", "adjusted_assoc_pct": "Salary Lift (%)", "pagerank": "Ecosystem Centrality", "community_label":"Community"},
            hover_data={"skill_label": False, "pagerank": ":.2f", "community_label": True, "demand_pct_full": ":.1f", "adjusted_assoc_pct": ":.1f"})
        fig.add_hline(y=0, line_dash="dash", line_color="#94a3b8")
        fig.update_traces(textposition="top center")
        show_fig(fig, height=550)

    with c2:
        st.subheader("Highest-Paying Co-Occurring Pairs")
        pair_rows = []
        for r in edges.sort_values("job_count", ascending=False).head(25).itertuples(index=False):
            c1_c, c2_c = to_col(r.skill_1), to_col(r.skill_2)
            if c1_c in sal_df.columns and c2_c in sal_df.columns:
                m = (sal_df[c1_c] == 1) & (sal_df[c2_c] == 1)
                if m.sum() >= 10:
                    pair_rows.append({"Pair": f"{r.label_1} + {r.label_2}", "Median Salary": sal_df.loc[m, "annual_salary"].median(), "Number of Jobs": int(m.sum())})
        ps = pd.DataFrame(pair_rows).sort_values("Median Salary").tail(12)
        fig = px.bar(ps, x="Median Salary", y="Pair", orientation="h", text="Number of Jobs", color_discrete_sequence=PALETTE)
        fig.update_traces(texttemplate="$%{x:,.0f} (n=%{text})", textposition="inside")
        show_fig(fig, height=500, r=60)

# Tab 5: Skill Network & Communities
with tab5:
    n1, n2 = st.columns([1.4, 1])
    with n1:
        g1, g2, g3 = st.columns(3)
        min_w = g1.slider("Min Shared Job Postings", 20, 400, 111, 5)
        color_by = g2.selectbox("Node Category", ["Louvain Community", "Salary Lift (%)"])
        focus = g3.selectbox("Spotlight Skill", ["All Skills"] + sorted(master["skill_label"].unique()))

        vis_e = edges[edges["job_count"] >= min_w]
        if focus != "All Skills":
            vis_e = vis_e[(vis_e["label_1"] == focus) | (vis_e["label_2"] == focus)]
            vis_nodes = master[master["skill_label"].isin(set(vis_e["label_1"]) | set(vis_e["label_2"]) | {focus})]
        else:
            vis_nodes = master

        pos_map = dict(zip(vis_nodes["skill_label"], zip(vis_nodes["x"], vis_nodes["y"])))
        ex, ey = [], []
        for r in vis_e.itertuples(index=False):
            if r.label_1 in pos_map and r.label_2 in pos_map:
                ex.extend([pos_map[r.label_1][0], pos_map[r.label_2][0], None])
                ey.extend([pos_map[r.label_1][1], pos_map[r.label_2][1], None])

        fig_g = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=1, color="rgba(148,163,184,0.3)"), hoverinfo="none", showlegend=False))
        if color_by == "Louvain Community":
            for clab, grp in vis_nodes.groupby("community_label"):
                fig_g.add_trace(go.Scatter(
                    x=grp["x"], y=grp["y"], mode="markers+text", name=clab, text=grp["skill_label"], textposition="top center",
                    hovertemplate="<b>%{text}</b><extra></extra>",
                    marker=dict(size=10 + grp["demand_pct_full"] * 0.6, color=COLORS.get(clab, "#38bdf8"))))
        else:
            fig_g.add_trace(go.Scatter(
                x=vis_nodes["x"], y=vis_nodes["y"], mode="markers+text", text=vis_nodes["skill_label"], textposition="top center",
                hovertemplate="<b>%{text}</b><extra></extra>",
                marker=dict(size=10 + vis_nodes["demand_pct_full"] * 0.6, color=vis_nodes["adjusted_assoc_pct"].fillna(0), colorscale="RdYlGn", cmid=0, colorbar=dict(title="Lift %"))))
        show_fig(fig_g, height=550, xaxis=dict(visible=False), yaxis=dict(visible=False))

    with n2:
        if focus == "All Skills":
            st.subheader("Strongest Tech Stack Pairings")
            st.caption("Top skill combinations by overlap similarity (Jaccard index).")
            df_c = edges.sort_values("jaccard", ascending=False).head(12).iloc[::-1].assign(
                label=lambda d: d["label_1"] + " + " + d["label_2"]
            )
        else:
            st.subheader(f"Top Companion Skills for {focus}")
            st.caption(f"Skills most tightly paired with {focus} across postings.")
            df_c = edges[(edges["label_1"] == focus) | (edges["label_2"] == focus)].assign(
                label=lambda d: d["label_2"].where(d["label_1"] == focus, d["label_1"])
            ).sort_values("jaccard", ascending=False).head(12).iloc[::-1]

        fig_c = px.bar(df_c, x="jaccard", y="label", orientation="h", text="jaccard",
                       color_discrete_sequence=PALETTE, labels={"jaccard": "Jaccard Similarity", "label": ""},
                       hover_data={"jaccard": ":.2f", "label": False})
        fig_c.update_traces(texttemplate="%{x:.2f}", textposition="inside")
        show_fig(fig_c, height=550, r=45)

    st.subheader("Detected Tech Stack Clusters")
    st.dataframe(comm_df.drop(columns=["all_skills", "community_id", "share_of_all_jobs_pct"], errors="ignore").rename(columns={
        "community_label": "Tech Stack Cluster",
        "number_of_skills": "Skills in Cluster",
        "jobs_mentioning_any_member": "Jobs having at least one member",
        "top_skills" : "Top Skills"})
                 , use_container_width=True, hide_index=True)
