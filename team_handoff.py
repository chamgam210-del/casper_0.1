# =============================================================================
# Team Handoff Module - Background Processing System
# =============================================================================
# This module implements a background processing system with job queues so that
# Casper can continue to respond normally while the planner team works in the background.

import asyncio
import logging
from typing import Dict, Any, Optional, AsyncIterator
from dataclasses import dataclass
from enum import Enum
import uuid
from datetime import datetime

# Configure logging
logger = logging.getLogger(__name__)

class JobStatus(Enum):
    PENDING = "pending"
    PROCESSING = "processing" 
    COMPLETED = "completed"
    FAILED = "failed"

@dataclass
class ProcessingJob:
    id: str
    query: str
    status: JobStatus
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    result: Optional[str] = None
    error: Optional[str] = None

class BackgroundTeamProcessor:
    """
    Manages background processing of complex queries using the planner team
    while allowing Casper to remain responsive for simple interactions.
    """
    
    def __init__(self, agent_router):
        self.agent_router = agent_router
        self.job_queue: asyncio.Queue = asyncio.Queue()
        self.active_jobs: Dict[str, ProcessingJob] = {}
        self.completed_jobs: Dict[str, ProcessingJob] = {}
        self.processor_task: Optional[asyncio.Task] = None
        self.is_running = False
        
        # Callback for when results are ready
        self.result_callback = None
        
    async def start(self):
        """Start the background processor"""
        if self.is_running:
            return
            
        self.is_running = True
        self.processor_task = asyncio.create_task(self._process_jobs())
        logger.info("🚀 Background team processor started")
        
    async def stop(self):
        """Stop the background processor"""
        self.is_running = False
        if self.processor_task:
            self.processor_task.cancel()
            try:
                await self.processor_task
            except asyncio.CancelledError:
                pass
        logger.info("🛑 Background team processor stopped")
        
    def set_result_callback(self, callback):
        """Set callback function to call when results are ready"""
        self.result_callback = callback
        
    async def submit_job(self, query: str) -> str:
        """Submit a complex query for background processing"""
        job_id = str(uuid.uuid4())
        job = ProcessingJob(
            id=job_id,
            query=query,
            status=JobStatus.PENDING,
            created_at=datetime.now()
        )
        
        self.active_jobs[job_id] = job
        await self.job_queue.put(job)
        
        logger.info(f"📋 Submitted job {job_id[:8]} for background processing: '{query[:50]}...'")
        return job_id
        
    async def _process_jobs(self):
        """Main background processing loop"""
        while self.is_running:
            try:
                # Wait for jobs with timeout to allow graceful shutdown
                job = await asyncio.wait_for(self.job_queue.get(), timeout=1.0)
                await self._process_single_job(job)
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"❌ Error in background processor: {e}")
                
    async def _process_single_job(self, job: ProcessingJob):
        """Process a single job using the planner team"""
        try:
            job.status = JobStatus.PROCESSING
            job.started_at = datetime.now()
            
            logger.info(f"🔄 Processing job {job.id[:8]}: '{job.query[:50]}...'")
            
            # Process with planner team
            result_parts = []
            async for token in self.agent_router.process_complex_query(job.query):
                result_parts.append(token)
                
            job.result = ''.join(result_parts)
            job.status = JobStatus.COMPLETED
            job.completed_at = datetime.now()
            
            # Move to completed jobs
            self.completed_jobs[job.id] = job
            del self.active_jobs[job.id]
            
            processing_time = (job.completed_at - job.started_at).total_seconds()
            logger.info(f"✅ Job {job.id[:8]} completed in {processing_time:.2f}s")
            
            # Notify via callback if result is substantial
            if self.result_callback and job.result and len(job.result.strip()) > 50:
                await self.result_callback(job.result.strip())
                
        except Exception as e:
            job.status = JobStatus.FAILED
            job.error = str(e)
            job.completed_at = datetime.now()
            
            self.completed_jobs[job.id] = job
            del self.active_jobs[job.id]
            
            logger.error(f"❌ Job {job.id[:8]} failed: {e}")
            
    def get_job_status(self, job_id: str) -> Optional[ProcessingJob]:
        """Get status of a specific job"""
        if job_id in self.active_jobs:
            return self.active_jobs[job_id]
        if job_id in self.completed_jobs:
            return self.completed_jobs[job_id]
        return None
        
    def get_active_jobs(self) -> Dict[str, ProcessingJob]:
        """Get all currently active jobs"""
        return self.active_jobs.copy()
        
    def get_completed_jobs(self) -> Dict[str, ProcessingJob]:
        """Get all completed jobs"""
        return self.completed_jobs.copy()
        
    async def wait_for_job(self, job_id: str, timeout: float = 30.0) -> Optional[str]:
        """Wait for a specific job to complete and return its result"""
        start_time = asyncio.get_event_loop().time()
        
        while (asyncio.get_event_loop().time() - start_time) < timeout:
            job = self.get_job_status(job_id)
            if not job:
                return None
                
            if job.status == JobStatus.COMPLETED:
                return job.result
            elif job.status == JobStatus.FAILED:
                raise Exception(f"Job failed: {job.error}")
                
            await asyncio.sleep(0.1)
            
        raise asyncio.TimeoutError(f"Job {job_id} did not complete within {timeout}s")

# Global instance
_background_processor: Optional[BackgroundTeamProcessor] = None

def get_background_processor(agent_router=None) -> BackgroundTeamProcessor:
    """Get or create the global background processor instance"""
    global _background_processor
    if _background_processor is None and agent_router:
        _background_processor = BackgroundTeamProcessor(agent_router)
    return _background_processor
