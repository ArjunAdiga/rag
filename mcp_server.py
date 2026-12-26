import os
import sys
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

load_dotenv()

MAX_DISTANCE = (
    0.6  # cosine distance; chunks farther than this are ignored (tune for your model)
)

embed_fn = embedding_functions.OpenAIEmbeddingFunction(  # what is embedding_functions , when u have chroma why do u need embedding model ?
    api_key=os.getenv("API_KEY"),
    api_base=os.getenv("BASE_URL"),
    model_name=os.getenv("EMBED_MODEL"),
)
chroma = chromadb.PersistentClient(path="./chromadbStorage")
collection = chroma.get_collection(name="gushwork", embedding_function=embed_fn)

mcp = FastMCP("gushwork-knowledge-base")


@mcp.tool()
def search_knowledge_base(query: str, n_results: int = 3) -> str:
    """Search Gushwork's internal PDF documents (policies, benefits, leave,
    medical cover, HR, hiring, internal processes). Returns matching text
    with its source file and page."""
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    parts = []
    for doc, meta, dist in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        if dist <= MAX_DISTANCE:
            parts.append(f"({meta['source']} p.{meta['page']})\n{doc}")

    if not parts:
        return "No relevant results found."
    return "\n\n---\n\n".join(parts)


if __name__ == "__main__":
    print("MCP server starting", file=sys.stderr)  # stderr only!
    mcp.run(transport="stdio")
