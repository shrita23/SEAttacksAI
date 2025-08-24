from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd

# Load the CSV file
df = pd.read_csv("attacks.csv")
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

db_location = "./chrome_langchain_db"
add_documents = not os.path.exists(db_location)

if add_documents:
    documents = []
    ids = []
    
    for i, row in df.iterrows():
        # Define primary data (page_content) by combining descriptive columns
        page_content = (
            f"Attack Type: {row['Attack_Type']}. "
            f"Sub-type: {row['Sub-type']}. "
            f"Scenario: {row['Scenario_Description']}. "
            f"Tactic: {row['Tactic_Used']}. "
            f"Result: {row['Payload_or_Result']}."
        )

        # Define metadata using contextual columns
        metadata = {
            "attack_id": row["Attack_ID"],
            "vector": row["Vector"],
            "threat_actor": row["Threat_Actor_Persona"],
            "target_profile": row["Target_Profile"],
            "motivation": row["Motivation"],
            "principle": row["Social_Engineering_Principle"],
            "example": row["Example_Source_or_Case"]
        }
        
        document = Document(
            page_content=page_content,
            metadata=metadata,
            id=str(i)
        )
        
        ids.append(str(i))
        documents.append(document)
        
vector_store = Chroma(
    collection_name="social_engineering_attacks",
    persist_directory=db_location,
    embedding_function=embeddings
)

if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)
    
retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}
)