"""
Add graph-like sentences directly to Mem0 (without enable_graph)
Useful when OSS mem0 doesn't support enable_graph; we can later build a graph
from the stored memories using heuristics.
"""
from pathlib import Path
from dotenv import load_dotenv
from mem0 import Memory

load_dotenv(Path(__file__).parent / '.env')

config = {
    "vector_store": {
        "provider": "chroma",
        "config": {
            "collection_name": "casper_memories",
            "path": "/home/chamz210/casper_0.3/casper/memory_db/chroma_db",
        }
    },
    "embedder": {
        "provider": "openai",
        "config": {"model": "text-embedding-3-small"}
    },
    "llm": {
        "provider": "openai",
        "config": {"model": "gpt-4o-mini"}
    },
    "history_db_path": "/home/chamz210/casper_0.3/casper/memory_db/mem0_history.db",
}

memory = Memory.from_config(config_dict=config)

sentences = [
    "Chamath works with Sara on the Casper AI project",
    "Sara reports to Dr. Johnson, who manages the AI team",
    "Dr. Johnson collaborates with Prof. Smith on research",
    "Chamath is friends with Mike",
    "Mike introduced Chamath to Sara at the conference",
]

for s in sentences:
    print(f"Adding: {s}")
    memory.add(s, user_id="casper_user")
print("Done adding sentences.")
