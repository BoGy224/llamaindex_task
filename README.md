# LLamaIndex task

## Directory Structure

The directory structure for this project is as follows:
```
/llamaindex_task/
├── resume_data/
├── .env
├── Pipfile
├── Pipfile.lock
├── main.py
```
* **resume_data/:** Contains the raw PDF files.

## Setup

* Initialize pipenv with dependencies

## Running script

1. Ensure the PDF files is placed in the **resume_data/** directory.
2. Get API keys from Pinecone and OpenAI.
3. Add your API keys an index name in **.env** file.
4. Run in comand line ```streamlit run main.py```