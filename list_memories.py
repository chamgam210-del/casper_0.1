"""
Memory Viewer Script
====================
Lists all memories stored in the Mem0 database with their details.
"""

import asyncio
import logging
import os
from datetime import datetime
from pathlib import Path
from mem0 import Memory

# Load environment variables from .env file
from dotenv import load_dotenv

# Load .env from the same directory as this script
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Silence Mem0's verbose logging
logging.getLogger("mem0").setLevel(logging.WARNING)
logging.getLogger("chromadb").setLevel(logging.WARNING)


async def list_all_memories():
    """List all memories stored in the Mem0 database."""
    
    try:
        # Initialize Mem0 with same config as agent_router.py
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
                "config": {
                    "model": "text-embedding-3-small",
                }
            },
            "llm": {
                "provider": "openai",
                "config": {
                    "model": "gpt-4o-mini",
                }
            },
            "history_db_path": "/home/chamz210/casper_0.3/casper/memory_db/mem0_history.db",
        }
        
        logger.info("Initializing Mem0 memory system...")
        memory = Memory.from_config(config_dict=config)
        
        # Get all memories for the user
        user_id = "casper_user"
        logger.info(f"Fetching all memories for user: {user_id}")
        
        # Use get_all() with user_id parameter
        result = memory.get_all(user_id=user_id)
        
        # Check if we got results
        if not result or 'results' not in result or len(result['results']) == 0:
            print("\n" + "="*70)
            print("No memories found in the database.")
            print("="*70)
            return
        
        all_memories = result['results']
        total_count = result.get('count', len(all_memories))
        
        # Display memories
        print("\n" + "="*70)
        print(f"CASPER MEMORY DATABASE - Total Memories: {total_count}")
        print("="*70)
        
        for idx, mem in enumerate(all_memories, 1):
            print(f"\n[Memory {idx}]")
            print(f"ID: {mem.get('id', 'N/A')}")
            print(f"Content: {mem.get('memory', 'N/A')}")
            
            # Display score if available
            score = mem.get('score')
            if score is not None:
                print(f"Relevance Score: {score:.4f}")
            
            # Display metadata if available
            metadata = mem.get('metadata', {})
            if metadata:
                created = metadata.get('created_at', 'N/A')
                updated = metadata.get('updated_at', 'N/A')
                if created != 'N/A':
                    print(f"Created: {created}")
                if updated != 'N/A':
                    print(f"Updated: {updated}")
            
            print("-" * 70)
        
        print(f"\nTotal: {total_count} memories")
        print("="*70 + "\n")
        
    except Exception as e:
        logger.error(f"Error listing memories: {e}", exc_info=True)


async def search_memories(query: str, limit: int = 5):
    """Search memories by query."""
    
    try:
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
                "config": {
                    "model": "text-embedding-3-small",
                }
            },
            "llm": {
                "provider": "openai",
                "config": {
                    "model": "gpt-4o-mini",
                }
            },
            "history_db_path": "/home/chamz210/casper_0.3/casper/memory_db/mem0_history.db",
        }
        
        logger.info("Initializing Mem0 memory system...")
        memory = Memory.from_config(config_dict=config)
        
        logger.info(f"Searching memories for: '{query}'")
        
        # Search memories
        results = memory.search(query, user_id="casper_user", limit=limit)
        
        if not results or not results.get('results'):
            print(f"\nNo memories found matching: '{query}'")
            return
        
        print("\n" + "="*70)
        print(f"SEARCH RESULTS for '{query}' - {len(results['results'])} matches")
        print("="*70)
        
        for idx, result in enumerate(results['results'], 1):
            print(f"\n[Result {idx}]")
            print(f"Memory: {result.get('memory', 'N/A')}")
            print(f"Score: {result.get('score', 'N/A'):.4f}")
            print("-" * 70)
        
        print()
        
    except Exception as e:
        logger.error(f"Error searching memories: {e}", exc_info=True)


async def delete_memory(memory_id: str):
    """Delete a specific memory by ID."""
    
    try:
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
                "config": {
                    "model": "text-embedding-3-small",
                }
            },
            "llm": {
                "provider": "openai",
                "config": {
                    "model": "gpt-4o-mini",
                }
            },
            "history_db_path": "/home/chamz210/casper_0.3/casper/memory_db/mem0_history.db",
        }
        
        logger.info("Initializing Mem0 memory system...")
        memory = Memory.from_config(config_dict=config)
        
        logger.info(f"Deleting memory: {memory_id}")
        memory.delete(memory_id=memory_id)
        
        print(f"\n✅ Memory {memory_id} deleted successfully.\n")
        
    except Exception as e:
        logger.error(f"Error deleting memory: {e}", exc_info=True)


async def reset_all_memories(force: bool = False):
    """Delete ALL memories from the database."""
    
    try:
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
                "config": {
                    "model": "text-embedding-3-small",
                }
            },
            "llm": {
                "provider": "openai",
                "config": {
                    "model": "gpt-4o-mini",
                }
            },
            "history_db_path": "/home/chamz210/casper_0.3/casper/memory_db/mem0_history.db",
        }
        
        logger.info("Initializing Mem0 memory system...")
        memory = Memory.from_config(config_dict=config)
        
        # Get all memories first
        user_id = "casper_user"
        result = memory.get_all(user_id=user_id)
        
        if not result or not result.get('results'):
            print("\n⚠️  No memories to reset.\n")
        else:
            all_memories = result['results']
            total = len(all_memories)
            
            # Confirm before deleting (unless force flag)
            if not force:
                print(f"\n⚠️  WARNING: About to delete {total} memories!")
                confirm = input("Type 'YES' to confirm: ")
                
                if confirm != "YES":
                    print("❌ Reset cancelled.\n")
                    return
            
            # Delete each memory
            logger.info(f"Deleting {total} memories...")
            deleted = 0
            
            for mem in all_memories:
                try:
                    memory_id = mem.get('id')
                    if memory_id:
                        memory.delete(memory_id=memory_id)
                        deleted += 1
                        print(f"🗑️  Deleted memory {deleted}/{total}")
                except Exception as e:
                    logger.error(f"Failed to delete {memory_id}: {e}")
            
            print(f"\n✅ Successfully deleted {deleted}/{total} vector memories.")
        
        # Also clear the local graph store
        from memory_graph import clear_graph
        cleared_graph = clear_graph()
        if cleared_graph:
            print("✅ Successfully cleared local graph memory.")
        
        print("🔄 All memory systems have been reset.\n")
        
    except Exception as e:
        logger.error(f"Error resetting memories: {e}", exc_info=True)


def main():
    """Main entry point with command options."""
    import sys
    
    if len(sys.argv) < 2:
        print("\nUsage:")
        print("  python list_memories.py list              # List all memories")
        print("  python list_memories.py search <query>    # Search memories")
        print("  python list_memories.py delete <id>       # Delete a memory by ID")
        print("  python list_memories.py reset             # Delete all memories (requires confirmation)")
        print("  python list_memories.py reset --force     # Delete all memories (no confirmation)")
        print()
        sys.exit(1)
    
    command = sys.argv[1].lower()
    
    if command == "list":
        asyncio.run(list_all_memories())
    elif command == "search":
        if len(sys.argv) < 3:
            print("Error: Please provide a search query")
            sys.exit(1)
        query = " ".join(sys.argv[2:])
        asyncio.run(search_memories(query))
    elif command == "delete":
        if len(sys.argv) < 3:
            print("Error: Please provide a memory ID to delete")
            sys.exit(1)
        memory_id = sys.argv[2]
        asyncio.run(delete_memory(memory_id))
    elif command == "reset":
        force = "--force" in sys.argv
        asyncio.run(reset_all_memories(force=force))
    else:
        print(f"Unknown command: {command}")
        print("Valid commands: list, search, delete, reset")
        sys.exit(1)


if __name__ == "__main__":
    main()