from dotenv import load_dotenv
import os

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core  import VectorStoreIndex
from llama_index.core import Settings
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.core.storage import StorageContext

from pinecone.db_control.models.serverless_spec import ServerlessSpec
from pinecone.grpc import PineconeGRPC
from llama_index.core import StorageContext, ServiceContext

from llama_index.readers.file import PDFReader

from llama_index.core import SimpleDirectoryReader
from llama_index.llms.openai import OpenAI
from openai import OpenAI as openAI
import streamlit as st
import pandas as pd
import json

import logging
import sys

logger = logging.getLogger()
logger.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')

stdout_handler = logging.StreamHandler(sys.stdout)
stdout_handler.setFormatter(formatter)

file_handler = logging.FileHandler('./logs.log')
file_handler.setLevel(logging.INFO)
file_handler.setFormatter(formatter)

load_dotenv()
RESUME_DIR = "./resume_data"
INDEX_NAME = os.environ["INDEX_NAME"]
PROMPT  = ("""Create a list of all resume files. 
            If there are several documents, create an array of JSON objects, where each object corresponds to one resume. 
            Don't skip any documents .
            For each files, presented in JSON list format with objects where the fields are:
            name, profession, experience_years, skills, achievements.
            In name column should be First Name, Second Name of candidate if it doesn't exist return Candidate [number of cadidate] 
            In profession should be name of cadidate's profession
            In experience_years coulmn should be if format '[number of years of experience] years' 
            In skills column should be a describe names of skills if format 'Excel, Microsoft Office, PowerPoint'
            In achievements column should be a top 5 canditates most importance achievements
            For example {"name": "Candidate 1","profession": "Aviation Electronics Technician","experience_years": "12 years","skills": "Excel, Microsoft Office, PowerPoint, MATLAB, labVIEW, troubleshooting, quality assurance","achievements": "1. Successfully maintained and repaired in-flight navigation and detection systems on aircraft.2. Contributed to a 55% reduction in backlog in the Navy's largest intermediate maintenance department. 3. Troubleshot radar systems and communication systems effectively.4. Collaborated with remote faculty to develop high-quality online courses.5. Wrote quality deficiency reports and technical discrepancies as a collateral duty inspector."}""")

pc = PineconeGRPC(api_key=os.getenv("PINECONE_API_KEY"))
openai_client = openAI(api_key=os.getenv("OPENAI_API_KEY"))
llm = OpenAI(model="gpt-3.5-turbo", temperature=0)

def get_or_create_index():
    names = [indexes["name"] for indexes in pc.list_indexes()]
    if INDEX_NAME in names:
        vector_store = PineconeVectorStore(pc.Index(INDEX_NAME))
        return VectorStoreIndex.from_vector_store(vector_store)
    else:
        pc.create_index(name=INDEX_NAME, dimension=1536,
                        spec = ServerlessSpec(cloud="aws",
                                              region="us-east-1"))
        docs = SimpleDirectoryReader(RESUME_DIR, required_exts=[".pdf"]).load_data()
        logging.debug(f"Read {len(docs)} documents from 'resumes' folder.")
        Settings.node_parser = SimpleNodeParser.from_defaults(chunk_size = 500,chunk_overlap = 20)
        Settings.embed_model = OpenAIEmbedding(model="text-embedding-ada-002")
        Settings.llm = llm
        vector_store = PineconeVectorStore(pc.Index(INDEX_NAME))
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        return VectorStoreIndex.from_documents(documents=docs,storage_context=storage_context,show_progress=True)

# -------------------- FUNCTION: EXTRACT SUMMARY --------------------
def extract_candidates_summary(index):
    response = index.as_query_engine().query(PROMPT)
    logging.debug(f"Raw JSON: {response.response}")
    try:
        import json
        candidates = json.loads(response.response)
        logging.debug(f"Succesfully parsed JSON. Candidates count: {len(candidates)}")
        return candidates
    except Exception as e:
        st.error("Could not parse LLM's results")
        logging.error(f"Error while parse: {e}")
        return []

# -------------------- STREAMLIT UI --------------------
st.set_page_config(page_title="Candidate Analyzer", layout="wide")
st.title("📄 Candidate Resume Analyzer")

index = get_or_create_index()
candidates = extract_candidates_summary(index)

# Ініціалізуємо стан
if "selected" not in st.session_state:
    st.session_state["selected"] = None

if candidates:
    st.subheader("📊 Candidates")

    # Створюємо таблицю з кнопками
    df = pd.DataFrame(candidates)
    logging.debug(f"Final table has {df.shape[0]} raws і {df.shape[1]} columns.")
    for _, row in df.iterrows():
        col1, col2, col3 = st.columns([2, 2, 1])
        with col1:
            if st.button(row["name"]):
                st.session_state["selected"] = row.to_dict()
        with col2:
            st.write(row["profession"])
        with col3:
            st.write(row["experience_years"])

    # Виведення деталей у окремому вікні
    if st.session_state["selected"]:
        cand = st.session_state["selected"]
        st.markdown("---")
        st.subheader(f"👤 Detail information about: {cand['name']}")
        details = (
            f"**Profession:** {cand['profession']}\n\n"
            f"**Experience (years):** {cand['experience_years']}\n\n"
            f"**Skills:** {', '.join(cand['skills']) if isinstance(cand['skills'], list) else cand['skills']}\n\n"
            f"**Achievements:** {', '.join(cand['achievements']) if isinstance(cand['achievements'], list) else cand['achievements']}"
        )
        st.text_area("Details", details, height=200)
else:
    st.warning("Could not recive information about candidates")