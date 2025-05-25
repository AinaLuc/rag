import os
import logging # Import logging
import rag
from openai import OpenAI, APIError, AuthenticationError, RateLimitError, APIConnectionError, OpenAIError  # Import the OpenAI client and specific exceptions
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException # Import HTTPException
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings.openai import OpenAIEmbeddings
from PyPDF2 import PdfReader, errors as PyPDF2Errors # Import errors from PyPDF2
from typing import List
from dotenv import load_dotenv
import faiss  # Correct FAISS import

app = FastAPI()
load_dotenv()

# Setup basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
logger.info("RAG application starting up.")

# Define custom exception
class ConfigurationError(Exception):
    pass

# Constants
MAX_QUERY_LENGTH = 2048

# Check for OPENAI_API_KEY
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    logger.critical("OPENAI_API_KEY is not set. Please configure this environment variable.")
    raise ConfigurationError("OPENAI_API_KEY is not set. Please configure this environment variable.")
else:
    logger.info("OPENAI_API_KEY is configured.")

# OpenAI API Key
client = OpenAI(api_key=openai_api_key)

# FAISS Index & Metadata Storage
embedding_model = OpenAIEmbeddings(openai_api_key=openai_api_key)
embedding_dim = 1536  # Dimension of OpenAI embeddings
faiss_index = faiss.IndexFlatL2(embedding_dim)
doc_map = {}

# Uploads Directory
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from a PDF file."""
    try:
        with open(pdf_path, "rb") as file:
            reader = PdfReader(file)
            text = "\n".join([page.extract_text() for page in reader.pages if page.extract_text()])
        return text
    except PyPDF2Errors.PdfReadError as e: # Catch specific PDF reading errors
        logger.error(f"Error processing PDF {pdf_path}: {e}")
        return ""
    except Exception as e: # Catch any other errors during PDF processing
        logger.error(f"Unexpected error processing PDF {pdf_path}: {e}")
        return ""


def process_document(file_path: str) -> bool:
    """Process PDF, extract text, split, embed, and store in FAISS. Returns True on success, False on failure."""
    global faiss_index, doc_map
    logger.info(f"Processing document: {file_path}")

    text = extract_text_from_pdf(file_path)
    if not text: # If PDF extraction failed, extract_text_from_pdf logs the error
        logger.error(f"Skipping embedding for {file_path} due to PDF processing error (text is empty).")
        return False
    logger.info(f"Extracted {len(text)} characters from {file_path}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_text(text)
    if not chunks:
        logger.info(f"No text chunks to process for {file_path}.")
        return True # Technically not an error, but nothing to embed
    logger.info(f"Created {len(chunks)} chunks for {file_path}")

    logger.info(f"Generating embeddings for {len(chunks)} chunks from {file_path}")
    try:
        embeddings = embedding_model.embed_documents(chunks)
        embeddings_np = np.array(embeddings, dtype=np.float32)
        if embeddings_np.size > 0 : # Check if embeddings_np is not empty
             logger.info(f"Embeddings generated. Shape: {embeddings_np.shape}, Dtype: {embeddings_np.dtype}")
    except AuthenticationError as e:
        logger.error(f"OpenAI Authentication Error during embedding for {file_path}: {e}")
        return False
    except RateLimitError as e:
        logger.error(f"OpenAI Rate Limit Error during embedding for {file_path}: {e}")
        return False
    except APIConnectionError as e:
        logger.error(f"OpenAI API Connection Error during embedding for {file_path}: {e}")
        return False
    except APIError as e:
        logger.error(f"OpenAI API Error during embedding for {file_path}: {e}")
        return False
    except OpenAIError as e:
        logger.error(f"General OpenAI Error during embedding for {file_path}: {e}")
        return False
    except Exception as e: # Catch any other unexpected errors during embedding
        logger.error(f"Unexpected error during embedding for {file_path}: {e}")
        return False

    if embeddings_np.size == 0: # This initial check is good
        logger.error(f"Embeddings generation resulted in an empty array for {file_path} prior to detailed validation.")
        return False

    # Specific validations for embeddings_np before FAISS add
    if embeddings_np is None:
        logger.critical(f"Embeddings_np is None for {file_path}. Skipping FAISS add.")
        return False
    elif not isinstance(embeddings_np, np.ndarray):
        logger.critical(f"Embeddings_np is not a numpy array for {file_path}. Type: {type(embeddings_np)}. Skipping FAISS add.")
        return False
    elif embeddings_np.ndim != 2:
        logger.critical(f"Embeddings_np for {file_path} does not have 2 dimensions. Shape: {embeddings_np.shape}. Skipping FAISS add.")
        return False
    elif embeddings_np.shape[0] == 0:
        logger.critical(f"Embeddings_np for {file_path} has 0 rows (no embeddings to add). Shape: {embeddings_np.shape}. Skipping FAISS add.")
        return False
    elif embeddings_np.shape[1] != embedding_dim:
        logger.critical(f"Embeddings_np for {file_path} has incorrect dimension {embeddings_np.shape[1]}. Expected: {embedding_dim}. Shape: {embeddings_np.shape}. Skipping FAISS add.")
        return False

    # Improved doc_map update logic
    start_index = faiss_index.ntotal
    faiss_index.add(embeddings_np)
    logger.info(f"Added {embeddings_np.shape[0]} embeddings to FAISS index. Total items in index now: {faiss_index.ntotal}")
    
    new_indices = [start_index + i for i in range(embeddings_np.shape[0])]
    # Ensure chunks and new_indices have the same length before zipping.
    # This should be guaranteed if embeddings_np.shape[0] corresponds to len(chunks)
    if len(new_indices) != len(chunks):
        logger.error(f"Mismatch between number of new FAISS indices ({len(new_indices)}) and number of chunks ({len(chunks)}) for {file_path}. Data inconsistency in doc_map may occur.")
        # Decide on a recovery strategy or just log and proceed if this case is possible
        # For now, we proceed but log a strong warning.
        # If embeddings_np.shape[0] was derived from chunks, this shouldn't happen.

    doc_map.update({new_idx: chunk for new_idx, chunk in zip(new_indices, chunks)})
    logger.info(f"Document {file_path} processed and FAISS index updated successfully. doc_map has {len(doc_map)} entries.")
    return True


@app.post("/upload/")
async def upload_pdf(file: UploadFile = File(...)):
    """Handle PDF upload, process document, and store embeddings."""
    logger.info(f"File upload initiated: {file.filename}")
    try:
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            buffer.write(await file.read())
        logger.info(f"File saved to: {file_path}")

        logger.info(f"Calling process_document for: {file_path}")
        if not process_document(file_path):
            # process_document logs specific errors (including potential exc_info for its own unexpected errors)
            logger.error(f"Processing document {file.filename} failed. See previous logs for details.") # Add a log here for clarity in endpoint context
            raise HTTPException(status_code=500, detail=f"Failed to process document {file.filename}. Check server logs for details.")
        logger.info(f"Successfully processed and indexed: {file.filename}")
        return {"message": f"Processed {file.filename} successfully!"}
    except IOError as e: # Specific error for file saving
        logger.error(f"IOError saving uploaded file {file.filename}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Error saving uploaded file.")
    except HTTPException as e: # If process_document or another part raises an HTTPException, re-raise it
        raise e
    except Exception as e: # Catch any other unexpected errors during file upload itself
        logger.critical(f"Unexpected error during file upload {file.filename}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="An unexpected server error occurred during file upload.")


def retrieve_documents(query: str, top_k=3) -> List[str]:
    """Retrieve relevant document chunks using FAISS similarity search."""
    logger.info(f"Retrieving documents for query (first 50 chars): {query[:50]}")
    query_embedding = None
    query_vector = None
    try:
        query_embedding = embedding_model.embed_query(query)
    except AuthenticationError as e:
        logger.error(f"OpenAI Authentication Error during query embedding: {e}", exc_info=True)
        return []
    except RateLimitError as e:
        logger.error(f"OpenAI Rate Limit Error during query embedding: {e}", exc_info=True)
        return []
    except APIConnectionError as e:
        logger.error(f"OpenAI API Connection Error during query embedding: {e}", exc_info=True)
        return []
    except APIError as e:
        logger.error(f"OpenAI API Error during query embedding: {e}", exc_info=True)
        return []
    except OpenAIError as e:
        logger.error(f"General OpenAI Error during query embedding: {e}", exc_info=True)
        return []
    except Exception as e: # Catch any other unexpected errors
        logger.critical(f"Unexpected error during query embedding: {e}", exc_info=True)
        return []

    if query_embedding is None:
        logger.error("Query embedding resulted in None after API call (should have been caught by specific exceptions).")
        return []
    
    query_vector = np.array([query_embedding], dtype=np.float32)
    logger.info(f"Query embedding generated. Preliminary shape: {query_vector.shape}, Dtype: {query_vector.dtype}")

    # Specific validations for query_vector
    if query_vector is None: # Redundant due to check above, but for completeness of pattern
        logger.critical("Query_vector is None. This should not happen if query_embedding was not None.")
        return []
    elif not isinstance(query_vector, np.ndarray):
        logger.critical(f"Query_vector is not a numpy array. Type: {type(query_vector)}. Cannot perform search.")
        return []
    elif query_vector.ndim != 2:
        logger.critical(f"Query_vector does not have 2 dimensions. Shape: {query_vector.shape}. Cannot perform search.")
        return []
    elif query_vector.shape[0] != 1:
        logger.critical(f"Query_vector does not have 1 row. Shape: {query_vector.shape}. Cannot perform search.")
        return []
    elif query_vector.shape[1] != embedding_dim:
        logger.critical(f"Query_vector has incorrect dimension {query_vector.shape[1]}. Expected: {embedding_dim}. Shape: {query_vector.shape}. Cannot perform search.")
        return []

    if faiss_index.ntotal == 0:
        logger.warning("FAISS index is empty. Cannot perform search.")
        return []

    # Validate top_k
    actual_top_k = min(top_k, faiss_index.ntotal)
    if top_k > faiss_index.ntotal: # ntotal > 0 due to check above
        logger.info(f"Requested top_k {top_k} is greater than index size {faiss_index.ntotal}. Will retrieve {actual_top_k} items.")
        
    distances, indices = faiss_index.search(query_vector, actual_top_k)
    logger.info(f"FAISS search performed with actual_top_k={actual_top_k}. Returned indices shape: {indices.shape}, distances shape: {distances.shape}")

    retrieved_docs = []
    if indices.size > 0: # Check if indices array is not empty
        for i in indices[0]: # Iterate through the first (and only) row of indices
            if i == -1: # FAISS can return -1 if k > ntotal or no more valid results
                logger.warning(f"FAISS search returned -1 index, indicating no more valid results for this query or k > ntotal.")
                continue # Skip -1 index
            if i in doc_map:
                retrieved_docs.append(doc_map[i])
            else:
                logger.error(f"Critical: FAISS search returned index {i} which is not in doc_map. Data inconsistency suspected. Index {i}, doc_map size {len(doc_map)}")
    
    logger.info(f"Retrieved {len(retrieved_docs)} documents after validation. Initial indices: {indices[0] if indices.size > 0 else 'empty'}")
    return retrieved_docs


@app.post("/query/")
async def query_rag(query: str = Form(...)):
    """Retrieve documents and generate a response using OpenAI's GPT-4."""
    # Input validation for the query
    if not query or not query.strip():
        logger.warning("Received an empty or whitespace-only query.")
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    
    if len(query) > MAX_QUERY_LENGTH:
        logger.warning(f"Query exceeds maximum length. Length: {len(query)}, Max: {MAX_QUERY_LENGTH}")
        raise HTTPException(status_code=413, detail=f"Query is too long. Maximum length is {MAX_QUERY_LENGTH} characters.")

    try:
        logger.info(f"Received query (first 50 chars): {query[:50]}") # Log after validation
        retrieved_docs = retrieve_documents(query) # retrieve_documents handles its own internal errors and logging
        logger.info(f"Retrieved {len(retrieved_docs)} documents for the query.")

        if not retrieved_docs:
            if faiss_index.ntotal == 0:
                 logger.info("No documents in FAISS index to query against for query.")
                 return {"response": "No documents have been uploaded or processed yet. Please upload a PDF first."}
            logger.info("No relevant documents found for the query, or an error occurred during retrieval phase.")
            # This is not an error condition for the endpoint itself, but a valid (empty) result.
            return {"response": "No relevant information found, or an error occurred while retrieving documents."}
        
        logger.info(f"First retrieved doc (first 100 chars): {retrieved_docs[0][:100]}")
        prompt = f"Using the following retrieved information: {retrieved_docs}, answer the query: {query}"
        logger.info(f"Sending prompt to OpenAI for query (first 50 chars): {query[:50]}")

        # Nested try-except for the OpenAI API call specifically
        try:
            response = client.chat.completions.create(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt}
                ]
            )
            content = response.choices[0].message.content
            logger.info(f"Received response from OpenAI for query (first 50 chars of query): {query[:50]}. Response content (first 100 chars): {content[:100]}")
            return {"response": content}
        except AuthenticationError as e:
            logger.error(f"OpenAI Authentication Error during chat completion: {e}", exc_info=True)
            raise HTTPException(status_code=503, detail="OpenAI Authentication Error. Please check API key and permissions.")
        except RateLimitError as e:
            logger.error(f"OpenAI Rate Limit Error during chat completion: {e}", exc_info=True)
            raise HTTPException(status_code=503, detail="OpenAI Rate Limit Exceeded. Please try again later.")
        except APIConnectionError as e:
            logger.error(f"OpenAI API Connection Error during chat completion: {e}", exc_info=True)
            raise HTTPException(status_code=503, detail="Error connecting to OpenAI. Please check your network.")
        except APIError as e: # This can be a broad category of API errors (e.g. server errors on OpenAI side)
            logger.error(f"OpenAI API Error during chat completion: {e}", exc_info=True)
            raise HTTPException(status_code=503, detail="OpenAI API Error. Please try again.")
        except OpenAIError as e: # A more general OpenAI error
            logger.error(f"General OpenAI Error during chat completion: {e}", exc_info=True)
            raise HTTPException(status_code=503, detail="An error occurred with the OpenAI service.")
        except Exception as e: # Catch any other unexpected errors during chat completion
            logger.critical(f"Unexpected error during chat completion for query '{query}': {e}", exc_info=True)
            raise HTTPException(status_code=500, detail="An unexpected server error occurred while generating the response.")
    except HTTPException as e: # Re-raise HTTPExceptions if they were raised intentionally (e.g. from chat completion block)
        raise e
    except Exception as e: # Top-level catch-all for any other unexpected errors in query_rag
        logger.critical(f"Critical unexpected error in query_rag endpoint for query '{query}': {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="An unexpected server error occurred.")
