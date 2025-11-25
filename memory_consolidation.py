"""
Intelligent Memory Consolidation System
========================================
Handles memory summarization, deduplication, conflict resolution, and graph/vector selection.
"""

import asyncio
import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import re

logger = logging.getLogger(__name__)


@dataclass
class PendingMemory:
    """Represents a memory waiting to be consolidated."""
    content: str
    messages: List[Dict]
    user_id: str
    timestamp: datetime
    metadata: Dict
    

class MemoryConsolidator:
    """
    Handles intelligent memory consolidation with:
    - Summarization
    - Conflict detection and resolution
    - Deduplication
    - Graph vs Vector memory selection
    """
    
    def __init__(self, memory_service):
        self.memory_service = memory_service
        self.pending_memories = []
        self.consolidation_threshold = 3  # Consolidate after N pending memories
        
        # Keywords that suggest relationships (use graph memory)
        self.relationship_keywords = [
            'works with', 'reports to', 'manages', 'collaborates', 
            'friend', 'family', 'knows', 'met', 'introduced',
            'team', 'colleague', 'partner', 'mentor'
        ]
        
        # Keywords that suggest corrections
        self.correction_keywords = [
            'not', 'actually', 'correction', 'meant', 'mistake',
            'should be', 'is really', 'i mean'
        ]
        
    async def add_pending_memory(
        self, 
        messages: List[Dict], 
        user_id: str, 
        metadata: Optional[Dict] = None
    ):
        """
        Add a memory to pending queue for consolidation.
        
        Args:
            messages: Conversation messages
            user_id: User identifier
            metadata: Optional metadata
        """
        try:
            # Extract content from messages
            content = self._extract_content(messages)
            
            if not content:
                logger.debug("No extractable content from messages")
                return
            
            # Create pending memory
            pending = PendingMemory(
                content=content,
                messages=messages,
                user_id=user_id,
                timestamp=datetime.now(),
                metadata=metadata or {}
            )
            
            self.pending_memories.append(pending)
            logger.info(f"📥 Added pending memory: {content[:50]}...")
            
            # Trigger consolidation if threshold reached
            if len(self.pending_memories) >= self.consolidation_threshold:
                await self.consolidate_pending_memories()
                
        except Exception as e:
            logger.error(f"Error adding pending memory: {e}", exc_info=True)
    
    def _extract_content(self, messages: List[Dict]) -> str:
        """Extract meaningful content from messages."""
        content_parts = []
        
        for msg in messages:
            role = msg.get('role', '')
            text = msg.get('content', '').strip()
            
            # Include user messages and assistant responses
            if role in ['user', 'assistant'] and text:
                content_parts.append(text)
        
        return " | ".join(content_parts)
    
    def _should_use_graph(self, content: str) -> bool:
        """
        Determine if memory should use graph storage.
        
        Graph memory is used for:
        - Relationships between people/entities
        - Organizational structures
        - Collaborations and connections
        
        Vector memory is used for:
        - Individual facts
        - Preferences
        - Temporary information
        """
        content_lower = content.lower()
        
        # Check for relationship keywords
        for keyword in self.relationship_keywords:
            if keyword in content_lower:
                logger.debug(f"🕸️ Using graph memory - detected '{keyword}'")
                return True
        
        # Check for multiple named entities (likely relationships)
        # Simple heuristic: capital letter followed by lowercase (proper nouns)
        proper_nouns = re.findall(r'\b[A-Z][a-z]+\b', content)
        if len(proper_nouns) >= 2:
            logger.debug(f"🕸️ Using graph memory - multiple entities: {proper_nouns}")
            return True
        
        # Default to vector for simple facts
        logger.debug("📊 Using vector memory - simple fact")
        return False
    
    async def consolidate_pending_memories(self):
        """
        Consolidate all pending memories:
        1. Summarize and extract key information
        2. Check for conflicts with existing memories
        3. Detect and merge duplicates
        4. Write to appropriate storage (graph vs vector)
        """
        if not self.pending_memories:
            return
        
        logger.info(f"🔄 Consolidating {len(self.pending_memories)} pending memories...")
        
        try:
            # Get existing memories for conflict detection
            existing_memories = await self._get_existing_memories()
            
            for pending in self.pending_memories:
                # Step 1: Check for corrections/conflicts
                conflict_result = await self._check_for_conflicts(
                    pending, 
                    existing_memories
                )
                
                if conflict_result['is_correction']:
                    # Update existing memory
                    await self._handle_correction(
                        conflict_result['old_memory'],
                        pending
                    )
                    continue
                
                # Step 2: Check for duplicates
                if await self._is_duplicate(pending, existing_memories):
                    logger.info(f"⏭️ Skipping duplicate memory: {pending.content[:50]}...")
                    continue
                
                # Step 3: Decide graph vs vector
                use_graph = self._should_use_graph(pending.content)
                
                # Step 4: Write to memory store
                await self._write_memory(pending, use_graph)
            
            # Clear pending memories
            consolidated_count = len(self.pending_memories)
            self.pending_memories.clear()
            
            logger.info(f"✅ Consolidated {consolidated_count} memories")
            
        except Exception as e:
            logger.error(f"Error during consolidation: {e}", exc_info=True)
    
    async def _get_existing_memories(self) -> List[Dict]:
        """Retrieve all existing memories for comparison."""
        try:
            # Wait for memory service to be ready
            if not self.memory_service.memory:
                logger.warning("Memory service not ready yet")
                return []
            
            result = self.memory_service.memory.get_all(user_id="casper_user")
            return result.get('results', [])
        except Exception as e:
            logger.error(f"Error fetching existing memories: {e}")
            return []
    
    async def _check_for_conflicts(
        self, 
        pending: PendingMemory, 
        existing: List[Dict]
    ) -> Dict:
        """
        Check if pending memory conflicts with existing ones.
        
        Returns:
            Dict with keys:
            - is_correction: bool
            - old_memory: Dict or None
            - reason: str
        """
        content_lower = pending.content.lower()
        
        # Check for correction keywords
        is_correction_phrase = any(
            keyword in content_lower 
            for keyword in self.correction_keywords
        )
        
        if not is_correction_phrase:
            return {'is_correction': False, 'old_memory': None, 'reason': ''}
        
        # Extract what's being corrected
        # Pattern: "my name is X not Y" or "actually it's X"
        
        # Search for conflicting memory
        for old_mem in existing:
            old_content = old_mem.get('memory', '').lower()
            
            # Simple conflict detection: overlapping subject matter
            # More sophisticated: use LLM to detect semantic conflicts
            if self._content_overlap(content_lower, old_content):
                logger.info(f"⚠️ Detected correction: '{pending.content[:40]}...'")
                return {
                    'is_correction': True,
                    'old_memory': old_mem,
                    'reason': 'Correction detected in user input'
                }
        
        return {'is_correction': False, 'old_memory': None, 'reason': ''}
    
    def _content_overlap(self, text1: str, text2: str, threshold: float = 0.3) -> bool:
        """Check if two texts have overlapping topics (simple word overlap)."""
        # Simple word-based overlap
        words1 = set(text1.split())
        words2 = set(text2.split())
        
        # Remove common stop words
        stop_words = {'the', 'a', 'an', 'is', 'was', 'are', 'were', 'my', 'i', 'me'}
        words1 -= stop_words
        words2 -= stop_words
        
        if not words1 or not words2:
            return False
        
        overlap = len(words1 & words2)
        overlap_ratio = overlap / min(len(words1), len(words2))
        
        return overlap_ratio >= threshold
    
    async def _handle_correction(self, old_memory: Dict, new_pending: PendingMemory):
        """
        Handle memory correction by deleting old and adding new.
        
        Args:
            old_memory: The memory to be corrected
            new_pending: The correcting memory
        """
        try:
            old_id = old_memory.get('id')
            old_content = old_memory.get('memory', '')
            
            logger.info(f"🔄 Correcting memory:")
            logger.info(f"   Old: {old_content}")
            logger.info(f"   New: {new_pending.content}")
            
            # Delete old memory
            if old_id and self.memory_service.memory:
                self.memory_service.memory.delete(memory_id=old_id)
                logger.info(f"🗑️ Deleted old memory: {old_id}")
            
            # Add corrected memory
            use_graph = self._should_use_graph(new_pending.content)
            await self._write_memory(new_pending, use_graph)
            
        except Exception as e:
            logger.error(f"Error handling correction: {e}", exc_info=True)
    
    async def _is_duplicate(
        self, 
        pending: PendingMemory, 
        existing: List[Dict],
        similarity_threshold: float = 0.85
    ) -> bool:
        """
        Check if pending memory is duplicate of existing ones.
        Uses simple text similarity for now.
        """
        pending_lower = pending.content.lower()
        
        for existing_mem in existing:
            existing_content = existing_mem.get('memory', '').lower()
            
            # Simple similarity: Jaccard index
            words_pending = set(pending_lower.split())
            words_existing = set(existing_content.split())
            
            if not words_pending or not words_existing:
                continue
            
            intersection = len(words_pending & words_existing)
            union = len(words_pending | words_existing)
            
            similarity = intersection / union if union > 0 else 0
            
            if similarity >= similarity_threshold:
                logger.info(
                    f"🔁 Duplicate detected (similarity: {similarity:.2f})\n"
                    f"   Existing: {existing_content[:50]}...\n"
                    f"   New: {pending_lower[:50]}..."
                )
                return True
        
        return False
    
    async def _write_memory(self, pending: PendingMemory, use_graph: bool):
        """Write memory to appropriate storage."""
        try:
            task = {
                "type": "add",
                "messages": pending.messages,
                "user_id": pending.user_id,
                "metadata": pending.metadata,
                "enable_graph": use_graph
            }
            
            # Queue for memory service
            self.memory_service.memory_queue.put(task)
            
            storage_type = "graph" if use_graph else "vector"
            logger.info(
                f"💾 Queued memory for {storage_type} storage: "
                f"{pending.content[:50]}..."
            )
            
        except Exception as e:
            logger.error(f"Error writing memory: {e}", exc_info=True)
    
    async def force_consolidation(self):
        """Force consolidation regardless of threshold."""
        await self.consolidate_pending_memories()