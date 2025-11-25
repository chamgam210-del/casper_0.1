#!/usr/bin/env python3
"""
Test Reranker Functionality
============================
Quick test to verify reranking is working correctly.
"""

import logging
from pathlib import Path
from dotenv import load_dotenv
from mem0 import Memory

# Load environment variables
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Silence verbose logging
logging.getLogger("mem0").setLevel(logging.WARNING)
logging.getLogger("chromadb").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)


def test_reranker():
    """Test reranking with sample queries."""
    
    logger.info("🧪 Testing Reranker Configuration...")
    
    # Initialize Mem0 with reranker
    config = {
        "vector_store": {
            "provider": "chroma",
            "config": {
                "collection_name": "casper_memories",
                "path": "/home/chamz210/casper_0.3/casper/memory_db/chroma_db",
            }
        },
        "graph_store": {
            "provider": "kuzu",
            "config": {
                "db": "/home/chamz210/casper_0.3/casper/memory_db/kuzu_graph.db"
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
        "reranker": {
            "provider": "sentence_transformer",
            "config": {
                "model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
                "device": "cpu",
                "max_length": 256
            }
        },
        "history_db_path": "/home/chamz210/casper_0.3/casper/memory_db/mem0_history.db",
    }
    
    logger.info("✅ Initializing Mem0 with reranker...")
    memory = Memory.from_config(config_dict=config)
    
    # Test queries
    test_queries = [
        ("What games do I play with Sarah?", True),  # Complex - should rerank
        ("What's my dog's name?", False),            # Simple - no rerank
        ("Tell me about the times when Leo and Sarah were together on rainy days", True),  # Complex - should rerank
    ]
    
    for query, should_rerank in test_queries:
        print("\n" + "="*70)
        print(f"Query: {query}")
        print(f"Expected rerank: {should_rerank} (words: {len(query.split())})")
        print("="*70)
        
        # Search with reranking
        results_with = memory.search(
            query=query,
            user_id="casper_user",
            limit=5,
            rerank=True
        )
        
        # Search without reranking
        results_without = memory.search(
            query=query,
            user_id="casper_user",
            limit=5,
            rerank=False
        )
        
        print("\n🔍 WITH Reranking:")
        for i, mem in enumerate(results_with.get('results', [])[:3], 1):
            score = mem.get('score', 0)
            text = mem.get('memory', 'N/A')
            print(f"  {i}. [{score:.3f}] {text[:60]}...")
        
        print("\n❌ WITHOUT Reranking:")
        for i, mem in enumerate(results_without.get('results', [])[:3], 1):
            score = mem.get('score', 0)
            text = mem.get('memory', 'N/A')
            print(f"  {i}. [{score:.3f}] {text[:60]}...")
        
        # Check if order changed
        with_order = [m.get('memory', '') for m in results_with.get('results', [])[:3]]
        without_order = [m.get('memory', '') for m in results_without.get('results', [])[:3]]
        
        if with_order != without_order:
            print("\n✅ Reranking changed result order!")
        else:
            print("\n⚠️  Order unchanged (might be already optimal)")
    
    print("\n" + "="*70)
    print("✅ Reranker test complete!")
    print("="*70)


if __name__ == "__main__":
    test_reranker()
