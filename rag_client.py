import os
import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from typing import Dict, List, Optional
from pathlib import Path

def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB backends in the project directory"""
    backends = {}
    current_dir = Path(".")
    
    # Look for ChromaDB directories
    # TODO: Create list of directories that match specific criteria (directory type and name pattern)
    chroma_dirs = [d for d in current_dir.iterdir() if d.is_dir() and "chroma" in d.name.lower()]

    # TODO: Loop through each discovered directory
    for chroma_dir in chroma_dirs:
        # TODO: Wrap connection attempt in try-except block for error handling
        try:
            # TODO: Initialize database client with directory path and configuration settings
            client = chromadb.PersistentClient(
                path=str(chroma_dir),
                settings=Settings(anonymized_telemetry=False)
            )

            # TODO: Retrieve list of available collections from the database
            collections = client.list_collections()

            # TODO: Loop through each collection found
            for col in collections:
                # TODO: Create unique identifier key combining directory and collection names
                key = f"{chroma_dir.name}/{col.name}"

                # TODO: Build information dictionary containing:
                try:
                    doc_count = col.count()
                except Exception:
                    doc_count = "N/A"

                backends[key] = {
                    # TODO: Store directory path as string
                    "directory": str(chroma_dir),
                    # TODO: Store collection name
                    "collection_name": col.name,
                    # TODO: Create user-friendly display name
                    "display_name": f"{col.name} ({chroma_dir.name}) [{doc_count} docs]",
                    # TODO: Get document count with fallback for unsupported operations
                    "doc_count": str(doc_count)
                }
                # TODO: Add collection information to backends dictionary (done above)

        # TODO: Handle connection or access errors gracefully
        except Exception as e:
            # TODO: Create fallback entry for inaccessible directories
            key = chroma_dir.name
            backends[key] = {
                # TODO: Include error information in display name with truncation
                "display_name": f"{chroma_dir.name} [Error: {str(e)[:50]}]",
                # TODO: Set appropriate fallback values for missing information
                "directory": str(chroma_dir),
                "collection_name": "",
                "doc_count": "0"
            }

    # TODO: Return complete backends dictionary with all discovered collections
    return backends

def initialize_rag_system(chroma_dir: str, collection_name: str):
    """Initialize the RAG system with specified backend (cached for performance)"""

    # TODO: Create a chomadb persistentclient
    client = chromadb.PersistentClient(
        path=chroma_dir,
        settings=Settings(anonymized_telemetry=False)
    )
    # Must use the same embedding function that was used at index time so query
    # vectors land in the same space as stored document vectors.
    embedding_function = OpenAIEmbeddingFunction(
        api_key=os.environ.get("OPENAI_API_KEY", ""),
        model_name="text-embedding-3-small"
    )
    # TODO: Return the collection with the collection_name
    collection = client.get_collection(collection_name, embedding_function=embedding_function)
    return collection, True, ""

MISSION_KEYWORDS = {
    "apollo_11": ["apollo 11", "apollo11"],
    "apollo_13": ["apollo 13", "apollo13"],
    "challenger": ["challenger", "sts-51l", "51-l"],
}

def detect_mission(query: str) -> Optional[str]:
    q = query.lower()
    for mission, keywords in MISSION_KEYWORDS.items():
        if any(kw in q for kw in keywords):
            return mission
    return None

def retrieve_documents(collection, query: str, n_results: int = 15,
                      mission_filter: Optional[str] = None) -> Optional[Dict]:
    """Retrieve relevant documents from ChromaDB with optional filtering"""

    where_filter = None

    resolved_filter = mission_filter or detect_mission(query)
    if resolved_filter and resolved_filter.lower() not in ("all", ""):
        where_filter = {"mission": {"$eq": resolved_filter}}

    # TODO: Execute database query with the following parameters:
    results = collection.query(
        # TODO: Pass search query in the required format
        query_texts=[query],
        # TODO: Set maximum number of results to return
        n_results=n_results,
        # TODO: Apply conditional filter (None for no filtering, dictionary for specific filtering)
        where=where_filter
    )

    # TODO: Return query results to caller
    return results

def format_context(documents: List[str], metadatas: List[Dict]) -> str:
    """Format retrieved documents into context"""
    if not documents:
        return ""
    
    # TODO: Initialize list with header text for context section
    context_parts = ["=== Retrieved NASA Mission Documents ==="]

    # TODO: Loop through paired documents and their metadata using enumeration
    for i, (doc, meta) in enumerate(zip(documents, metadatas)):
        # TODO: Extract mission information from metadata with fallback value
        mission = meta.get("mission", "unknown")
        # TODO: Clean up mission name formatting (replace underscores, capitalize)
        mission = mission.replace("_", " ").title()
        # TODO: Extract source information from metadata with fallback value
        source = meta.get("source", "Unknown Source")
        # TODO: Extract category information from metadata with fallback value
        category = meta.get("document_category", "general")
        # TODO: Clean up category name formatting (replace underscores, capitalize)
        category = category.replace("_", " ").title()

        # TODO: Create formatted source header with index number and extracted information
        header = f"\n[Source {i + 1}] Mission: {mission} | File: {source} | Type: {category}"
        # TODO: Add source header to context parts list
        context_parts.append(header)

        # TODO: Check document length and truncate if necessary
        max_length = 1500
        # TODO: Add truncated or full document content to context parts list
        if len(doc) > max_length:
            context_parts.append(doc[:max_length] + "...")
        else:
            context_parts.append(doc)

    # TODO: Join all context parts with newlines and return formatted string
    return "\n".join(context_parts)