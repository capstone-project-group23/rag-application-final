################################################################################################################################################################
import streamlit as st
import altair as alt
from supabase import create_client, Client
import pandas as pd
from PIL import Image
import json
from rag_pipeline import run_rag
import json
import os
import requests
from streamlit_lottie import st_lottie

# Load Lottie JSON
# @st.cache_data
def load_lottiefile(filepath: str):
    with open(filepath, "r") as f:
        return json.load(f)

# Load the config JSON file
#@st.cache_data
def load_config():
    with open("src/config.json", "r") as f:
        return json.load(f)

config_data = load_config()

if st.button("🔄 Refresh Data"):
    st.cache_data.clear()  # Clears only the data cache
    st.rerun()             # Forces the app to reload fresh data

# Load logo image
image = Image.open("src/logo/iith.jpg")

# Read credentials from environment variables
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    st.error("Supabase credentials are not set. Please set SUPABASE_URL and SUPABASE_KEY as environment variables.")
    st.stop()

#@st.cache_resource
def init_supabase():
    return create_client(SUPABASE_URL, SUPABASE_KEY)

supabase: Client = init_supabase()

#@st.cache_data(ttl=300)  # Refresh cache every 300 seconds
def get_data():
    response = supabase.table("rag_metrics").select("*").range(0, 9999).execute()
    return pd.DataFrame(response.data)

df = get_data()

# Normalize nested JSON column
input_vars_df = pd.json_normalize(df["input_variable"])

def extract_first(dataset):
    if isinstance(dataset, list) and len(dataset) > 0:
        return dataset[0]
    return dataset

input_vars_df["input_dataset"] = input_vars_df["input_dataset"].apply(extract_first)

df = df.drop(columns=["input_variable"]).reset_index(drop=True)
input_vars_df = input_vars_df.reset_index(drop=True)
df = pd.concat([df, input_vars_df], axis=1)

st.set_page_config(
    layout="wide",  # This expands the content area to use more horizontal space
    page_title="RAG"
)

# --------------------- UI Header ------------------------
st.subheader("Group 23 - RAG Application - RAGBench Dataset")

st.markdown(
    """
    <style>
        /* Make sidebar thinner */
        [data-testid="stSidebar"] {
            min-width: 200px;
            width: 200px;
        }

        /* Expand main content area */
        .main {
            margin-left: 220px; /* Slight offset for sidebar padding */
        }

        /* Optional: reduce padding in the main container */
        .block-container {
            padding-top: 1rem;
            padding-bottom: 1rem;
            padding-left: 2rem;
            padding-right: 2rem;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------- Sidebar: Shared Filters ----------------

# Sidebar: Selection Level (Dataset vs Domain)
selection_level = st.sidebar.radio("View Level", ["Dataset", "Domain"], horizontal=True)

if selection_level == "Dataset":
    selected_value = st.sidebar.selectbox("Dataset", sorted(df["input_dataset"].dropna().unique()), key="dataset_sidebar")
else:
    dataset_domain_map = {
    "pubmedqa": "Bio-medical Research",
    "covidqa": "Bio-medical Research",
    "hotpotqa": "General Knowledge",
    "msmarco": "General Knowledge",
    "hagrid": "General Knowledge",
    "expertqa": "General Knowledge",
    "delucionqa": "Customer Support",
    "emanual": "Customer Support",
    "techqa": "Customer Support",
    "finqa": "Finance",
    "tatqa": "Finance"}
    df["domain"] = df["input_dataset"].map(dataset_domain_map)
    selected_value = st.sidebar.selectbox("Domain", sorted(df["domain"].dropna().unique()), key="domain_sidebar")

st.sidebar.write(f"🔎 Number of rows fetched: {len(df)}")

# ---------------- Tabs ----------------
tab1, tab2, tab3, tab4 = st.tabs(["Best Config", "Individual Config Metrics", "Comparison Config Metrics", "🤖 RAG Bot"])


#-------------Tab 1---------------------

with tab1:
    # st.header("Best Configuration for Selected Dataset")

    if selection_level == "Dataset":
        st.header(f"Best Configuration for Dataset: **{selected_value}**")
    else:
        st.header(f"Best Configuration for Domain: **{selected_value}**")

    if selection_level == "Dataset":
        df3 = df[df["input_dataset"] == selected_value]
    else:
        df3 = df[df["domain"] == selected_value]

    group_fields = [
        "vector_db", "embedding_model", "chunking_type", "reranking_model",
        "repacking_strategy", "summarization_model", "generator_model", "template"
    ]

    metrics = [
        "context_relevance", "context_utilization", "adherence", "completeness",
        "hallucination_auroc", "relevance_rmse", "utilization_rmse"
    ]

    if df3.empty:
        st.warning("No data available for the selected dataset.")
    else:
        # Group and compute mean of metrics
        grouped = df3.groupby(group_fields)[metrics].mean().reset_index()

        # Normalize each metric
        norm_cols = []
        for metric in metrics:
            min_val = grouped[metric].min()
            max_val = grouped[metric].max()
            if min_val == max_val:
                norm = 1.0
            else:
                norm = (grouped[metric] - min_val) / (max_val - min_val)

            if metric in ["relevance_rmse", "utilization_rmse"]:
                norm = 1 - norm  # Invert because lower is better

            norm_col = f"{metric}_norm"
            grouped[norm_col] = norm
            norm_cols.append(norm_col)

        # Calculate total normalized score
        grouped["total_score"] = grouped[norm_cols].sum(axis=1)

        # Sort and select top 3 configurations
        top_n = 5
        best_configs = grouped.sort_values(by="total_score", ascending=False).head(top_n)

        # st.markdown("### 🏆 Top 5 Configurations Leaderboard")

        podium = best_configs.reset_index(drop=True)
        
        # Top 3 - Podium Style
        col1, col2, col3 = st.columns([1, 1.2, 1])  # 2nd, 1st, 3rd

        if len(podium) >= 1:
            with col1:
                st.markdown("### 🥇 1st")
                st.markdown(f"**Vector DB:** <span style='color:#2E8B57;font-weight: bold;'>{podium.loc[0, 'vector_db']}</span>", unsafe_allow_html=True)
                st.markdown(f"**Summarization:** <span style='color:#2E8B57;font-weight: bold;'>{podium.loc[0, 'summarization_model']}</span>", unsafe_allow_html=True)
                st.markdown(f"**Generator:** <span style='color:#2E8B57;font-weight: bold;'>{podium.loc[0, 'generator_model']}</span>", unsafe_allow_html=True)
                st.markdown(f"**Reranking Model:** <span style='color:#2E8B57;font-weight: bold;'>{podium.loc[0, 'reranking_model']}</span>", unsafe_allow_html=True)
        
        if len(podium) >= 2:
            with col2:
                st.markdown("### 🥈 2nd")
                st.markdown(f"**Vector DB:** <span style='color:#2E8B57;font-weight: bold;'>{podium.loc[1, 'vector_db']}</span>", unsafe_allow_html=True)
                st.markdown(f"**Summarization:** <span style='color:#2E8B57;font-weight: bold;'>{podium.loc[1, 'summarization_model']}</span>", unsafe_allow_html=True)
                st.markdown(f"**Generator:** <span style='color:#2E8B57;font-weight: bold;'>{podium.loc[1, 'generator_model']}</span>", unsafe_allow_html=True)
                st.markdown(f"**Reranking Model:** <span style='color:#2E8B57;font-weight: bold;'>{podium.loc[1, 'reranking_model']}</span>", unsafe_allow_html=True)
        
        if len(podium) >= 3:
            with col3:
                st.markdown("### 🥉 3rd")
                st.markdown(f"**Vector DB:** <span style='color:#2E8B57;font-weight: bold;'>{podium.loc[2, 'vector_db']}</span>", unsafe_allow_html=True)
                st.markdown(f"**Summarization:** <span style='color:#2E8B57;font-weight: bold;'>{podium.loc[2, 'summarization_model']}</span>", unsafe_allow_html=True)
                st.markdown(f"**Generator:** <span style='color:#2E8B57;font-weight: bold;'>{podium.loc[2, 'generator_model']}</span>", unsafe_allow_html=True)
                st.markdown(f"**Reranking Model:** <span style='color:#2E8B57;font-weight: bold;'>{podium.loc[2, 'reranking_model']}</span>", unsafe_allow_html=True)

            if len(podium) >= 4:
        
                # 4th and 5th below
                st.markdown("### 🎖️ Honorable Mentions")
                
                for idx in range(3, min(5, len(podium))):  # only access rows that exist
                    config = podium.iloc[idx]
                    with st.expander(f"#{idx+1} - Vector DB: {config['vector_db']}"):
                        st.markdown(f"**Summarization Model:** <span style='color:#3399FF;font-weight: bold;'>{config['summarization_model']}</span>", unsafe_allow_html=True)
                        st.markdown(f"**Generator Model:** <span style='color:#3399FF;font-weight: bold;'>{config['generator_model']}</span>", unsafe_allow_html=True)
                        st.markdown(f"**Reranking Model:** <span style='color:#3399FF;font-weight: bold;'>{config['reranking_model']}</span>", unsafe_allow_html=True)

        st.markdown(f"### Top {top_n} Configurations Based on Normalized Score")
        st.dataframe(
                    best_configs[group_fields + metrics + ["total_score"]]
                    .style.format(precision=3),
                    width=1400  # You can increase or decrease this based on screen size
                )
        st.markdown("<br><br><br>", unsafe_allow_html=True)  # Adds vertical space

# ---------------- TAB 2 ----------------
with tab2:
    if selection_level == "Dataset":
        df1 = df[df["input_dataset"] == selected_value]
        selected_dataset = selected_value
    else:
        # Domain-level: Add one more selectbox in second-level slicers
        available_datasets = sorted(df[df["domain"] == selected_value]["input_dataset"].dropna().unique())
        selected_dataset = st.selectbox("Select Dataset in Domain", available_datasets, key="domain_dataset_inside_tab1")
        df1 = df[df["input_dataset"] == selected_dataset]
        
    # Create two columns
    col1, col2 = st.columns(2)

    # First column slicers
    with col1:
        # vector_db = st.selectbox("Vector DB", sorted(df1["vector_db"].dropna().unique()))
        vector_db_options = sorted(df1["vector_db"].dropna().unique())
        vector_db = st.selectbox("Vector DB", vector_db_options, index=0 if vector_db_options else None)
        chunking_type_options = sorted(df1["chunking_type"].dropna().unique())
        # chunking_type = st.selectbox("Chunking Type", sorted(df1["chunking_type"].dropna().unique()))
        chunking_type = st.selectbox("Chunking Type", chunking_type_options, index=0 if chunking_type_options else None)
        repacking_strategy_options = sorted(df1["repacking_strategy"].dropna().unique())
        repacking_strategy = st.selectbox("Repacking Strategy", repacking_strategy_options, index=0 if repacking_strategy_options else None)
        # repacking_strategy = st.selectbox("Repacking Strategy", sorted(df1["repacking_strategy"].dropna().unique()))
        # generator_model = st.selectbox("Generator Model", sorted(df1["generator_model"].dropna().unique()))
        generator_model_options = sorted(df1["generator_model"].dropna().unique())
        generator_model = st.selectbox("Generator Model", generator_model_options, index=0 if generator_model_options else None)
        
    with col2:
        embedding_model_options = sorted(df1["embedding_model"].dropna().unique())
        embedding_model = st.selectbox("Embedding Model", embedding_model_options, index=0 if embedding_model_options else None)
        # embedding_model = st.selectbox("Embedding Model", sorted(df1["embedding_model"].dropna().unique()))
        # reranking_model = st.selectbox("Reranking Model", sorted(df1["reranking_model"].dropna().unique()))
        reranking_model_options = sorted(df1["reranking_model"].dropna().unique())
        reranking_model = st.selectbox("Reranking Model", reranking_model_options, index=0 if reranking_model_options else None)
        # summarization_model = st.selectbox("Summarization Model", sorted(df1["summarization_model"].dropna().unique()))
        summarization_model_options = sorted(df1["summarization_model"].dropna().unique())
        summarization_model = st.selectbox("Summarization Model", summarization_model_options, index=0 if summarization_model_options else None)
        # template = st.selectbox("Template Used", sorted(df1["template"].dropna().unique()))
        template_options = sorted(df1["template"].dropna().unique())
        template = st.selectbox("Template Used", template_options, index=0 if template_options else None)

    # Apply filters
    filtered_df = df1[
        (df1["vector_db"] == vector_db) &
        (df1["embedding_model"] == embedding_model) &
        (df1["chunking_type"] == chunking_type) &
        (df1["reranking_model"] == reranking_model) &
        (df1["repacking_strategy"] == repacking_strategy) &
        (df1["summarization_model"] == summarization_model) &
        (df1["generator_model"] == generator_model) &
        (df1["template"] == template)
    ]

    metrics = [
        "context_relevance", "context_utilization", "adherence", "completeness",
        "hallucination_auroc", "relevance_rmse", "utilization_rmse"
    ]

    metric_averages = {metric: filtered_df[metric].mean() for metric in metrics}

    avg_df = pd.DataFrame({
        "Metric": list(metric_averages.keys()),
        "Average": list(metric_averages.values())
    })

    st.subheader("Metric Averages for Selected Configuration")

    chart = (
        alt.Chart(avg_df)
        .mark_bar()
        .encode(
            x=alt.X("Metric:N", sort=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Average:Q"),
            color=alt.Color("Metric:N", legend=None),
            tooltip=["Metric", "Average"]
        )
        .properties(height=400, width=800)
    )

    col1, col2, col3 = st.columns([1, 6, 1])
    with col2:
        st.altair_chart(chart, use_container_width=False)
    
# ---------------- TAB 3 ----------------

with tab3:
    if selection_level == "Dataset":
        df2 = df[df["input_dataset"] == selected_value]
    else:
        df2 = df[df["domain"] == selected_value]

    st.header("Metric Comparison Across Configurations")
    
    col1, col2 = st.columns(2)
    
    # First column slicers
    with col1:
        vector_dbs = st.multiselect("Vector DB", df2["vector_db"].dropna().unique())
        chunking_types = st.multiselect("Chunking Type", df2["chunking_type"].dropna().unique())
        repacking_strategies = st.multiselect("Repacking Strategy", df2["repacking_strategy"].dropna().unique())
        generator_models = st.multiselect("Generator Model", df2["generator_model"].dropna().unique())
    with col2:
        embedding_models = st.multiselect("Embedding Model", df2["embedding_model"].dropna().unique())
        reranking_models = st.multiselect("Reranking Model", df2["reranking_model"].dropna().unique())
        summarization_models = st.multiselect("Summarization Model", df2["summarization_model"].dropna().unique())
        templates = st.multiselect("Templates Used", df2["template"].dropna().unique())
    # Apply filters
    filtered_df = df2.copy()

    if vector_dbs:
        filtered_df = filtered_df[filtered_df["vector_db"].isin(vector_dbs)]
    if embedding_models:
        filtered_df = filtered_df[filtered_df["embedding_model"].isin(embedding_models)]
    if chunking_types:
        filtered_df = filtered_df[filtered_df["chunking_type"].isin(chunking_types)]
    if reranking_models:
        filtered_df = filtered_df[filtered_df["reranking_model"].isin(reranking_models)]
    if repacking_strategies:
        filtered_df = filtered_df[filtered_df["repacking_strategy"].isin(repacking_strategies)]
    if summarization_models:
        filtered_df = filtered_df[filtered_df["summarization_model"].isin(summarization_models)]
    if generator_models:
        filtered_df = filtered_df[filtered_df["generator_model"].isin(generator_models)]
    if templates:
        filtered_df = filtered_df[filtered_df["template"].isin(templates)]        

    group_fields = [
        "input_dataset", "vector_db", "embedding_model", "chunking_type", "reranking_model",
        "repacking_strategy", "summarization_model", "generator_model", "template"
    ]

    metrics = [
        "context_relevance", "context_utilization", "adherence", "completeness",
        "hallucination_auroc", "relevance_rmse", "utilization_rmse"
    ]

    grouped_df = (
        filtered_df.groupby(group_fields)[metrics]
        .mean()
        .reset_index()
    )

    grouped_df["config_label"] = grouped_df[group_fields].agg(" | ".join, axis=1)

    chart_df = grouped_df.melt(
        id_vars=["config_label"],
        value_vars=metrics,
        var_name="Metric",
        value_name="Average"
    )

    chart = (
        alt.Chart(chart_df)
        .mark_bar()
        .encode(
            x=alt.X("Metric:N", title="Metric", sort=metrics, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Average:Q", title="Average Score"),
            color=alt.Color("config_label:N", title="Configuration",
                            legend=alt.Legend(orient="bottom", columns=2, labelFontSize=12, titleFontSize=14)),
            xOffset="config_label:N",
            tooltip=["config_label", "Metric", "Average"]
        )
        .properties(
            width=1000,
            height=500,
            title="Grouped Bar Chart: Metric Comparison by Configuration"
        )
    )

    st.altair_chart(chart, use_container_width=True)

# --------- Handle RAG state cleanup (before tab4 renders) ---------

if selection_level == "Dataset":
    input_dataset = selected_value
else:
    # For Domain selection, pick the first dataset from that domain
    datasets_in_domain = df[df["domain"] == selected_value]["input_dataset"].dropna().unique()
    if len(datasets_in_domain) == 0:
        st.warning("No datasets available for selected domain.")
        st.stop()
    input_dataset = sorted(datasets_in_domain)[0]  # Pick first in alphabetical order

# ---------------- TAB 4 ----------------

with tab4:
    st.markdown(f"### 🔧 Parameters for Dataset: `{input_dataset}`")

    params = config_data.get(input_dataset, {})
    if not params:
        st.warning("No parameters found for the selected dataset.")
        st.stop()

    display_keys = [
        "vector_db", "embedding_model", "reranking_model",
        "repacking_strategy", "summarization_model", "generator_model"
    ]

    cols = st.columns(2)  # 2 columns

    for idx, key in enumerate(display_keys):
        value = params.get(key)
        if value is not None:
            col = cols[idx % 2]  # Alternate between col[0] and col[1]
            with col:
                st.markdown(f"**{key.replace('_', ' ').title()}**: **{value}**")

    questions = params.get("questions", [])
    if not questions:
        st.warning("No sample questions found in config for this dataset.")
        st.stop()

    user_query = st.selectbox("🔍 Select a question to ask:", questions, key="rag_user_query")

    # Clear response if user changes question
    #if user_query != st.session_state["last_user_query"]:
    #    st.session_state["rag_response"] = None

    # Button to trigger
    if st.button("Generate Answer", key="generate_rag_answer") and user_query.strip():
        st.session_state["last_user_query"] = user_query.strip()

        # Show flashy loading animation or spinner
        # Show flashy loading animation or spinner
        loading_placeholder = st.empty()
        lottie_json = load_lottiefile("src/logo/Lottie_Animation.json")
        
        with loading_placeholder.container():
            st.markdown("⚡ Bot is thinking...")
            st_lottie(lottie_json, speed=1, loop=True, quality="high", height=100)  # 👈 Smaller size
        
        try:
            response = run_rag(user_query.strip(), input_dataset)
            st.session_state["rag_response"] = response
        except Exception as e:
            st.error(f"Error during RAG processing: {e}")
            st.session_state["rag_response"] = None
        
        # Clear the animation after processing
        loading_placeholder.empty()

    # Display result
    response = st.session_state.get("rag_response", None)
    if response:
        st.subheader("📢 Answer")
        st.markdown("<br><br>", unsafe_allow_html=True)  # Adds vertical space
        st.write(response)

################################################################################################################################################################