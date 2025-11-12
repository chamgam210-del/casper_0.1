"""
Test Memory Service
===================
Quick test to verify memory service is working correctly.
"""

import asyncio
import logging
import time
from pathlib import Path
from dotenv import load_dotenv

# Load environment
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)

from memory_service import get_memory_service

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Silence verbose logging
logging.getLogger("chromadb").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)


async def test_memory_service():
    """Test the memory service with sample writes."""
    
    print("="*70)
    print("TESTING CASPER MEMORY SERVICE")
    print("="*70)
    
    # Get memory service
    service = get_memory_service()
    
    # Start service
    print("\n1. Starting memory service...")
    service.start()
    time.sleep(1)  # Give it a moment to initialize
    
    # Queue some test writes
    print("\n2. Queueing test memory writes...")
    
    test_messages = [
        "The user mentioned they love playing tennis on weekends.",
        "User's favorite programming language is Python.",
        "User has a meeting scheduled for 3 PM tomorrow.",
    ]
    
    start_time = time.time()
    
    for i, msg in enumerate(test_messages, 1):
        service.queue_memory_write(
            messages=msg,
            user_id="test_user",
            metadata={"test": True, "sequence": i}
        )
        print(f"   ✅ Queued write #{i}")
    
    queue_time = time.time() - start_time
    print(f"\n   ⚡ All writes queued in {queue_time:.4f}s (non-blocking!)")
    
    # Check queue
    print(f"\n3. Queue size: {service.get_queue_size()} pending tasks")
    
    # Wait for processing
    print("\n4. Waiting for background processing to complete...")
    wait_time = 0
    max_wait = 30
    
    while service.get_queue_size() > 0 and wait_time < max_wait:
        await asyncio.sleep(1)
        wait_time += 1
        print(f"   ⏳ Queue size: {service.get_queue_size()} (waited {wait_time}s)")
    
    if service.get_queue_size() == 0:
        print("   ✅ All tasks processed!")
    else:
        print("   ⚠️ Timeout - some tasks still pending")
    
    # Stop service
    print("\n5. Stopping memory service...")
    service.stop()
    
    total_time = time.time() - start_time
    print(f"\n{'='*70}")
    print(f"TEST COMPLETE - Total time: {total_time:.2f}s")
    print(f"{'='*70}")
    
    # Verify memories were written
    print("\n6. Verifying memories were stored...")
    from mem0 import Memory
    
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
    result = memory.get_all(user_id="test_user")
    
    print(f"\n   Found {len(result.get('results', []))} memories for test_user")
    
    if result.get('results'):
        print("\n   Recent test memories:")
        for mem in result['results'][-3:]:
            print(f"   - {mem.get('memory', 'N/A')[:80]}")
    
    print("\n✅ Memory service test complete!")


if __name__ == "__main__":
    asyncio.run(test_memory_service())
