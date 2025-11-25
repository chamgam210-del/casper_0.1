"""
Test Graph Memory
=================
Add some test memories with graph relationships to visualize.
"""

import asyncio
from pathlib import Path
from dotenv import load_dotenv
from memory_service import get_memory_service

load_dotenv(Path(__file__).parent / '.env')


async def add_test_graph_memories():
    """Add test memories with graph relationships."""
    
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
    
    # Use the background memory service to queue graph-enabled writes
    service = get_memory_service()
    service.start()

    print("Adding test graph memories...\n")

    # Test memories with relationships
    test_memories = [
        "Chamath works with Sara on the Casper AI project",
        "Sara reports to Dr. Johnson, who manages the AI team",
        "Dr. Johnson collaborates with Prof. Smith on research",
        "Chamath is friends with Leo's previous owner Mike",
        "Mike introduced Chamath to Sara at the conference",
    ]

    for i, mem in enumerate(test_memories, 1):
        print(f"[{i}/{len(test_memories)}] Queuing: {mem}")
        # Queue as a simple string message and request graph extraction
        service.queue_memory_write(
            messages=mem,
            user_id="casper_user",
            metadata={"source": "test", "enable_graph": True},
            enable_graph=True
        )
        print(f"   ✅ Queued\n")

    print("✅ All test graph memories queued!")
    print("\nNow run: uv run python view_graph_memory.py view")


if __name__ == "__main__":
    asyncio.run(add_test_graph_memories())
