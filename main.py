import os
import faiss
import json
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from langchain_cohere import ChatCohere, CohereEmbeddings


load_dotenv()

COHERE_KEY = os.getenv("COHERE_API_KEY")

llm = ChatCohere(model="command-r-08-2024",cohere_api_key=COHERE_KEY)
embeddings = CohereEmbeddings(model="embed-english-v3.0",cohere_api_key=COHERE_KEY)


def retrieve_data(query):

    projects = pd.read_csv("data/project.csv")
    addresses = pd.read_csv("data/ProjectAddress.csv")
    configs = pd.read_csv("data/ProjectConfiguration.csv")
    variants = pd.read_csv("data/ProjectConfigurationVariant.csv")

    # join (left join projects -> address -> configuration -> variant)
    df = (
        projects.rename(columns={"id":"project_id"})
        .merge(addresses, left_on="project_id", right_on="projectId", how="left")
        .merge(configs.rename(columns={"id":"configuration_id"}), left_on="project_id", right_on="projectId", how="left")
        .merge(variants, left_on="configuration_id", right_on="configurationId", how="left")
    )

    df["bhk"] = df["type"]
    df["city"] = df["cityId"]
    
    # create a denormalized text field used for embeddings & semantic matching
    def make_search_text(row):
        parts = [
            str(row.get("projectName","") or ""),
            str(row.get("projectSummary","") or ""),
            str(row.get("aboutProperty","") or ""),
            str(row.get("fullAddress","") or ""),
            f"Price: {row.get('price') or ''}",
            f"BHK: {row.get('type') or ''}",
        ]
        return " | ".join([p for p in parts if p])

    df['search_text'] = df.apply(make_search_text, axis=1)


    embedding_vectors = embeddings.embed_documents(df["search_text"].tolist())
    embedding_vectors = np.array(embedding_vectors).astype("float32")

    # === Build FAISS Index ===
    dim = embedding_vectors.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embedding_vectors)

    faiss.write_index(index, "property_index.faiss")


    data_extraction_prompt = f"""
    You are a real-estate assistant. Extract the following structured filters from the query.
    1.City (e.g., Pune, Mumbai)
    2.BHK (e.g., 2BHK, 3BHK)
    3.Budget (e.g., 12000000) return just the number
    4.Readiness (READY_TO_MOVE / UNDER_CONSTRUCTION)
    5.Locality or soft intents (e.g., near metro, near IT park)
    6.Project Name (optional)

    Return just the values for each filter
    Return whole data in json

    query = {query}
    """

    parameters = llm.predict(data_extraction_prompt).strip()
    parameters = parameters.replace("```json", "").replace("```", "")
    filters = json.loads(parameters)
    print(filters)
    filtered_df = df.copy()

    # --- BHK ---
    if filters.get("BHK"):
        filtered_df = filtered_df[
        filtered_df["type"].astype(str).str.lower() == str(filters["BHK"]).lower()]
        print(filtered_df)

    # --- Budget ---
    if filters.get("Budget"):
        budget = int(filters["Budget"])
        filtered_df = filtered_df[filtered_df["price"] <= budget]
        print(filtered_df)

    # --- Readiness ---
    if filters.get("Readiness"):
        filtered_df = filtered_df[
            filtered_df["status"].astype(str).str.lower() == str(filters["Readiness"]).lower()
        ]
        print(filtered_df)

    # fallback if nothing matches filters
    if filtered_df.empty:
        print("⚠️ No structured matches found — expanding search to full dataset.")
        filtered_df = df.copy()

    # === Step 3: Semantic search (on filtered subset) ===
    query_embedding = np.array(embeddings.embed_query(query)).astype("float32")
    subset_embeddings = embedding_vectors[filtered_df.index]

    # build temporary FAISS index on subset
    subset_index = faiss.IndexFlatL2(dim)
    subset_index.add(subset_embeddings)

    k = min(5, len(filtered_df))
    distances, indices = subset_index.search(np.array([query_embedding]), k)

    top_results = filtered_df.iloc[indices[0]]
    print(f"✅ Retrieved {len(top_results)} matching results")


    # === Step 4: Generate a summary using only CSV data ===
    summary_prompt = f"""
    Here is the user query 
    query: {query}

    Here are the results
    Records:
    {top_results[["projectName","city","bhk","price","status","fullAddress"]].to_string(index=False)}

    Write a short summary (2 to 4 sentences) for the user mentioning city, BHK, average price range(price should be in lakhs or crores), and readiness status.
    If no relavant data found according to the user preference say no properties found under the given conditions.
    """

    summary = llm.predict(summary_prompt)


    # === Step 5: Generate property/project cards ===
    def format_price(p):
        if pd.isna(p): return "N/A"
        if p >= 1e7:
            return f"₹{p/1e7:.2f} Cr"
        elif p >= 1e5:
            return f"₹{p/1e5:.0f} L"
        return f"₹{p:.0f}"

    cards = ""
    for _, row in top_results.iterrows():
        cards += (
            f"Title: {row.get('projectName')}\n"
            f"City: {row.get('city')}\n"
            f"Locality: {row.get('fullAddress')}\n"
            f"BHK: {row.get('bhk')}\n"
            f"Price: {format_price(row.get('price'))}\n"
            f"Status: {row.get('status')}\n"
            f"Amenities: {row.get('aboutProperty', '')}\n"
            f"URL: /{row.get('projectName')}/{row.get('slug')}\n\n"
        )

    return f"{summary} \n\n Properties: \n\n{cards}"

retrieve_data("2BHK in pune under 1 crore")