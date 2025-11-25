"""
Memory Service - Background Worker
===================================
Handles all memory write operations in a separate thread to avoid blocking
the main voice conversation loop.
"""

import logging
import threading
import queue
import time
from typing import Dict, Any, List
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)

from mem0 import Memory
import atexit

# Configure logging
logger = logging.getLogger(__name__)

class MemoryService:
    """
    Background service that processes memory write operations asynchronously.
    Uses a queue and dedicated worker thread to decouple from main program.
    """
    
    def __init__(self):
        """Initialize the memory service."""
        self.memory_queue = queue.Queue()
        self.worker_thread = None
        self.running = False
        self.shutting_down = False  # Flag to reject new writes during shutdown
        self.memory = None
        self._lock = threading.Lock()
        
        logger.info("📝 Memory Service initialized")
    
    def initialize_memory(self):
        """Initialize the Mem0 memory system with Kuzu graph support."""
        try:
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
            
            self.memory = Memory.from_config(config_dict=config)
            logger.info("✅ Mem0 memory system initialized in worker thread with Kuzu graph + Reranker")
            logger.info(f"   ChromaDB: /home/chamz210/casper_0.3/casper/memory_db/chroma_db")
            logger.info(f"   Kuzu Graph: /home/chamz210/casper_0.3/casper/memory_db/kuzu_graph.db")
            logger.info(f"   Reranker: sentence_transformer (cross-encoder/ms-marco-MiniLM-L-6-v2)")
            logger.info(f"   History DB: /home/chamz210/casper_0.3/casper/memory_db/mem0_history.db")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize Mem0 in worker: {e}")
            self.memory = None
    
    def start(self):
        """Start the background worker thread."""
        if self.running:
            logger.warning("⚠️ Memory service already running")
            return
        
        self.running = True
        self.worker_thread = threading.Thread(
            target=self._worker_loop,
            name="MemoryWorker",
            # Do NOT make this a daemon thread; we want to join it on shutdown
            daemon=False
        )
        self.worker_thread.start()
        logger.info("🚀 Memory service worker thread started")
    
    def stop(self):
        """Stop the background worker thread gracefully."""
        if not self.running:
            return
        
        # Set shutdown flag IMMEDIATELY to reject new writes
        self.shutting_down = True
        
        # Check if there are pending tasks
        pending_count = self.memory_queue.qsize()
        if pending_count > 0:
            logger.info(f"🛑 Stopping memory service... ({pending_count} pending tasks)")
            logger.info("⏳ Waiting for pending memory writes to complete...")
        else:
            logger.info("🛑 Stopping memory service...")
        
        self.running = False
        
        # Send stop signal
        self.memory_queue.put(None)
        
        # Wait for worker to finish processing queued tasks
        try:
            # Wait up to 15s for the worker to drain the queue and exit
            if self.worker_thread:
                logger.info("⏳ Waiting for memory worker thread to finish...")
                self.worker_thread.join(timeout=15.0)
                if self.worker_thread.is_alive():
                    logger.warning("⚠️ Memory worker thread did not exit within 15s - forcing shutdown")
                else:
                    logger.info("✓ Memory worker thread exited cleanly")
        except Exception:
            logger.exception("Error while joining memory worker thread")
        
        # Explicitly cleanup memory object to close database connections
        try:
            if self.memory:
                # Force close any open database connections
                if hasattr(self.memory, 'graph_store') and hasattr(self.memory.graph_store, 'client'):
                    logger.info("🔌 Closing Kuzu database connection...")
                    # Kuzu database cleanup happens automatically when connection is destroyed
                    del self.memory.graph_store.client
                
                # Clear the memory object
                self.memory = None
                logger.info("✅ Memory object cleaned up")
        except Exception:
            logger.exception("Error during memory cleanup")
        
        logger.info("✅ Memory service stopped")
    
    def _worker_loop(self):
        """Main worker loop that processes memory tasks from the queue."""
        logger.info("🔄 Memory worker thread running")
        
        # Initialize memory in the worker thread
        self.initialize_memory()
        
        if not self.memory:
            logger.error("❌ Memory initialization failed - worker thread exiting")
            return
        
        while self.running:
            try:
                # Block until a task arrives (with timeout for graceful shutdown)
                task = self.memory_queue.get(timeout=1.0)
                
                if task is None:  # Shutdown signal
                    logger.info("🛑 Received shutdown signal")
                    break
                
                # Process the memory task (synchronous call)
                self._process_task_sync(task)
                self.memory_queue.task_done()
                
            except queue.Empty:
                # Timeout - just continue (allows checking self.running)
                continue
            except Exception as e:
                logger.error(f"❌ Error in memory worker loop: {e}", exc_info=True)
                time.sleep(1.0)  # Brief pause before retrying
        
        logger.info("Memory worker thread exiting")
    
    def _process_task_sync(self, task: Dict[str, Any]):
        """
        Process a single memory task (synchronous version for worker thread).
        
        Args:
            task: Dictionary with task details (type, data, etc.)
        """
        task_type = task.get("type")
        start_time = time.time()
        
        try:
            if task_type == "add":
                # Add memory task
                messages = task.get("messages", [])
                user_id = task.get("user_id", "casper_user")
                metadata = task.get("metadata", {})
                enable_graph = task.get("enable_graph", False) or metadata.get("enable_graph", False)
                
                logger.info(f"📝 Adding memory for user: {user_id}")
                
                # Normalize content for mem0.add
                # mem0.add may accept either a raw string or list of messages
                result = None
                try:
                    result = self.memory.add(messages, user_id=user_id, metadata=metadata)
                except TypeError:
                    # Fallback: if messages is a list of dicts, join into a single string
                    if isinstance(messages, list):
                        joined = "\n".join([m.get('content', str(m)) if isinstance(m, dict) else str(m) for m in messages])
                        result = self.memory.add(joined, user_id=user_id, metadata=metadata)
                    else:
                        result = self.memory.add(str(messages), user_id=user_id, metadata=metadata)

                duration = time.time() - start_time
                logger.info(f"✅ Memory added successfully in {duration:.2f}s")

                if duration > 3.0:
                    logger.warning(f"⚠️ Slow memory write: {duration:.2f}s")

                # Graph extraction is now handled automatically by Mem0 when graph_store is configured
                # The enable_graph flag is used for detection but extraction happens automatically
                if enable_graph:
                    logger.info(f"🕸️ Graph extraction enabled - Mem0 will automatically extract entities/relations")
                
            elif task_type == "consolidate":
                # Periodic consolidation/cleanup task
                user_id = task.get("user_id", "casper_user")
                logger.info(f"🔄 Running memory consolidation for user: {user_id}")
                
                # TODO: Implement consolidation logic (deduplication, cleanup, etc.)
                # For now, just log
                duration = time.time() - start_time
                logger.info(f"✅ Consolidation complete in {duration:.2f}s")
                
            else:
                logger.warning(f"⚠️ Unknown task type: {task_type}")
        
        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"❌ Error processing {task_type} task after {duration:.2f}s: {e}", exc_info=True)
    
    def queue_memory_write(
        self,
        messages: List[Dict[str, str]],
        user_id: str = "casper_user",
        metadata: Dict[str, Any] = None,
        enable_graph: bool = False
    ):
        """
        Queue a memory write operation (non-blocking).
        
        Args:
            messages: List of conversation messages to store
            user_id: User identifier
            metadata: Optional metadata to attach
        """
        # Reject new writes if shutting down OR not running
        if self.shutting_down or not self.running:
            logger.warning("⚠️ Memory service shutting down - rejecting new write")
            return
        
        task = {
            "type": "add",
            "messages": messages,
            "user_id": user_id,
            "metadata": metadata or {},
            "enable_graph": enable_graph,
            "timestamp": datetime.now().isoformat()
        }
        
        try:
            self.memory_queue.put_nowait(task)
            logger.debug(f"📤 Memory write queued (queue size: {self.memory_queue.qsize()})")
        except queue.Full:
            logger.error("❌ Memory queue full - dropping write task")
    
    def queue_consolidation(self, user_id: str = "casper_user"):
        """
        Queue a memory consolidation task.
        
        Args:
            user_id: User identifier
        """
        if not self.running:
            logger.warning("⚠️ Memory service not running - cannot queue consolidation")
            return
        
        task = {
            "type": "consolidate",
            "user_id": user_id,
            "timestamp": datetime.now().isoformat()
        }
        
        try:
            self.memory_queue.put_nowait(task)
            logger.debug("📤 Memory consolidation queued")
        except queue.Full:
            logger.error("❌ Memory queue full - dropping consolidation task")
    
    def get_queue_size(self) -> int:
        """Get the current size of the memory queue."""
        return self.memory_queue.qsize()


# =============================================================================
# Global Memory Service Instance
# =============================================================================
_memory_service = None
_service_lock = threading.Lock()

def get_memory_service() -> MemoryService:
    """
    Get or create the global memory service instance (singleton).
    
    Returns:
        MemoryService: The global memory service instance
    """
    global _memory_service
    
    if _memory_service is None:
        with _service_lock:
            # Double-check locking pattern
            if _memory_service is None:
                _memory_service = MemoryService()
    
    return _memory_service


# Ensure the global memory service is stopped cleanly on interpreter exit
def _shutdown_memory_service_on_exit():
    global _memory_service
    try:
        if _memory_service is not None:
            logger.info("atexit: stopping global memory service")
            _memory_service.stop()
    except Exception:
        logger.exception("Error during atexit memory service shutdown")

atexit.register(_shutdown_memory_service_on_exit)


# =============================================================================
# Standalone Service Runner
# =============================================================================

def main():
    """
    Run memory service as a standalone process.
    Useful for testing or running as a separate daemon.
    """
    import signal
    
    # Configure logging for standalone mode
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - [%(name)s] %(message)s'
    )
    
    # Silence verbose libraries
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    
    logger.info("="*70)
    logger.info("CASPER MEMORY SERVICE - Standalone Mode")
    logger.info("="*70)
    
    # Create and start service
    service = get_memory_service()
    service.start()
    
    # Handle graceful shutdown
    def signal_handler(sig, frame):
        logger.info("\n🛑 Shutdown signal received")
        service.stop()
        exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    logger.info("✅ Memory service running (Ctrl+C to stop)")
    logger.info("   Waiting for memory tasks...")
    
    # Keep main thread alive
    try:
        while True:
            time.sleep(1)
            # Periodic status update
            if service.get_queue_size() > 0:
                logger.info(f"📊 Queue size: {service.get_queue_size()}")
    except KeyboardInterrupt:
        logger.info("\n🛑 Keyboard interrupt received")
        service.stop()


if __name__ == "__main__":
    main()
