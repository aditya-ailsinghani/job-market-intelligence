import streamlit as st
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI
import os

# Page config
st.set_page_config(
    page_title="Job Market Intelligence",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Job Market Intelligence")
st.caption("Powered by NLP, Machine Learning & RAG | LinkedIn Job Postings 2024")

BASE_PATH = os.path.join(os.path.dirname(__file__), '..', 'data') if '__file__' in dir() else '/content/data'

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv(f"{BASE_PATH}/processed/postings_enriched.csv")
    skill_demand = pd.read_csv(f"{BASE_PATH}/processed/skill_demand.csv")
    clustered = pd.read_csv(f"{BASE_PATH}/processed/clustered_jobs.csv")
    skill_salary = pd.read_csv(f"{BASE_PATH}/processed/skill_salary.csv")
    return df, skill_demand, clustered, skill_salary

@st.cache_resource
def load_rag():
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = np.load(f"{BASE_PATH}/processed/embeddings.npy")
    rag_sample = pd.read_csv(f"{BASE_PATH}/processed/rag_sample.csv")
    return embedder, embeddings, rag_sample

def retrieve_jobs(query, embedder, embeddings, rag_sample, n=5):
    query_emb = embedder.encode([query])[0]
    norms = np.linalg.norm(embeddings, axis=1)
    query_norm = np.linalg.norm(query_emb)
    similarities = np.dot(embeddings, query_emb) / (norms * query_norm + 1e-9)
    top_indices = similarities.argsort()[::-1][:n]
    return rag_sample.iloc[top_indices]

df, skill_demand, clustered, skill_salary = load_data()

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Market Overview", "Skill Intelligence", "Role Clusters", "AI Query Interface"])

# Page 1
if page == "Market Overview":
    st.header("Market Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Job Postings", f"{len(df):,}")
    col2.metric("With Salary Data", f"{df['normalized_salary'].notna().sum():,}")
    col3.metric("Median Salary", f"${df['normalized_salary'].median():,.0f}")
    col4.metric("States Covered", f"{df['state'].nunique()}")

    st.subheader("Job Postings by Experience Level")
    exp_counts = df["formatted_experience_level"].value_counts().reset_index()
    exp_counts.columns = ["Experience Level", "Count"]
    st.bar_chart(exp_counts.set_index("Experience Level"))

    st.subheader("Median Salary by Experience Level")
    exp_order = ["Internship", "Entry level", "Associate", "Mid-Senior level", "Director", "Executive"]
    exp_salary = df.groupby("formatted_experience_level")["normalized_salary"].median()
    exp_salary = exp_salary.reindex([e for e in exp_order if e in exp_salary.index])
    st.bar_chart(exp_salary)

# Page 2
elif page == "Skill Intelligence":
    st.header("Skill Intelligence")

    st.subheader("Top In-Demand Technical Skills")
    top_n = st.slider("Show top N skills", 10, 30, 20)
    st.bar_chart(skill_demand.head(top_n).set_index("skill")["count"])

    st.subheader("Top Skills by Median Salary (min 20 job postings)")
    skill_salary_filtered = (
        skill_salary[skill_salary["job_count"] >= 20]
        .sort_values("median_salary", ascending=False)
        .head(20)
    )
    st.bar_chart(skill_salary_filtered.set_index("skill")["median_salary"])

# Page 3
elif page == "Role Clusters":
    st.header("Role Clusters")

    st.subheader("Job Distribution by Cluster")
    cluster_counts = clustered["cluster_name"].value_counts()
    st.bar_chart(cluster_counts)

    st.subheader("Median Salary by Cluster")
    real_salary = clustered[clustered["normalized_salary"] > 0]
    cluster_salary = real_salary.groupby("cluster_name")["normalized_salary"].median().sort_values(ascending=False)
    st.bar_chart(cluster_salary)

    st.subheader("Browse Jobs by Cluster")
    selected_cluster = st.selectbox("Select a cluster", sorted(clustered["cluster_name"].unique()))
    filtered = clustered[clustered["cluster_name"] == selected_cluster][
        ["title", "normalized_salary", "formatted_experience_level", "state", "remote_allowed"]
    ].head(50)
    st.dataframe(filtered)

# Page 4
elif page == "AI Query Interface":
    st.header("AI Query Interface")
    st.caption("Ask questions about the job market. Answers are grounded in real job posting data.")

    api_key = st.text_input("Enter your DeepSeek API Key", type="password")
    user_question = st.text_area("Ask a question", placeholder="What skills do I need to become a Machine Learning Engineer?")

    if st.button("Ask") and api_key and user_question:
        with st.spinner("Searching job postings and generating answer..."):
            try:
                embedder, embeddings, rag_sample = load_rag()
                top_jobs = retrieve_jobs(user_question, embedder, embeddings, rag_sample)

                context = "Here are relevant job postings:\n\n"
                for i, row in top_jobs.iterrows():
                    salary_str = f"${row['normalized_salary']:,.0f}" if row["normalized_salary"] > 0 else "Not disclosed"
                    context += (
                        f"Job: {row['title']} | "
                        f"Experience: {row['formatted_experience_level']} | "
                        f"Location: {row['location']} | "
                        f"Skills: {row['extracted_skills_str']} | "
                        f"Salary: {salary_str}\n\n"
                    )

                llm_client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
                response = llm_client.chat.completions.create(
                    model="deepseek-chat",
                    messages=[
                        {"role": "system", "content": "You are a job market intelligence assistant. Answer questions using only the job posting data provided. Be specific and cite job titles and salaries when relevant. If data is insufficient, say so clearly."},
                        {"role": "user", "content": f"Context:\\n{context}\\nQuestion: {user_question}"}
                    ],
                    max_tokens=500
                )

                st.success("Answer:")
                st.write(response.choices[0].message.content)

                st.subheader("Source Jobs Used")
                for _, row in top_jobs.iterrows():
                    with st.expander(f"{row['title']} — {row['location']}"):
                        st.write(f"**Skills:** {row['extracted_skills_str']}")
                        st.write(f"**Experience:** {row['formatted_experience_level']}")
                        salary_str = f"${row['normalized_salary']:,.0f}" if row['normalized_salary'] > 0 else "Not disclosed"
                        st.write(f"**Salary:** {salary_str}")
            except Exception as e:
                st.error(f"Error: {e}")