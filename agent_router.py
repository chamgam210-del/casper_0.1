# =============================================================================
# Agent Router Module
# =============================================================================
# This module implements a sophisticated routing system that uses a fast LLM
# classifier to route user queries to either a direct answer agent or a
# specialized planner team with multiple expert agents.

import os
import logging
from typing import AsyncIterable, Dict, Any, List, Optional
import asyncio
from datetime import datetime

# AutoGen components
from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.teams import SelectorGroupChat
from autogen_agentchat.conditions import TextMentionTermination, MaxMessageTermination
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core import CancellationToken
from autogen_core.memory import MemoryContent
from autogen_core import Image as AutoGenImage
from autogen_agentchat.messages import BaseAgentEvent, BaseChatMessage, MultiModalMessage
from typing import Sequence
from team_handoff import get_background_processor, JobStatus

# Mem0 for persistent memory
from mem0 import Memory
from autogen_ext.memory.mem0 import Mem0Memory

# Memory service for background processing
from memory_service import get_memory_service
from memory_consolidation import MemoryConsolidator

# MCP workbench for web search
from mcp_tools import create_web_search_workbench

# Configure logging
logger = logging.getLogger(__name__)

# Reduce AutoGen logging verbosity - set to ERROR only
logging.getLogger("autogen_core").setLevel(logging.ERROR)
logging.getLogger("autogen_core.events").setLevel(logging.ERROR)
logging.getLogger("autogen_agentchat").setLevel(logging.ERROR)
logging.getLogger("autogen_ext").setLevel(logging.ERROR)

# Reduce Mem0 logging verbosity - set to WARNING only (hide INFO/DEBUG)
logging.getLogger("mem0").setLevel(logging.WARNING)
logging.getLogger("mem0.memory.main").setLevel(logging.WARNING)
logging.getLogger("mem0.memory.kuzu_memory").setLevel(logging.WARNING)
logging.getLogger("mem0.vector_stores.chroma").setLevel(logging.WARNING)

# =============================================================================
# Dummy Tool Functions (MCP Placeholders)
# =============================================================================

async def web_search_mcp(query: str) -> List[Dict[str, str]]:
    """Web search via MCP with source citations"""
    logger.info(f"MCP web search for: {query}")
    return [
        {
            "title": f"Research Results for {query}",
            "url": "https://example.com/source1",
            "snippet": f"Comprehensive information about {query} from reliable academic sources.",
            "source": "Academic Database",
            "credibility": "High"
        },
        {
            "title": f"Analysis of {query}",
            "url": "https://example.com/source2", 
            "snippet": f"Expert analysis and data regarding {query} with statistical backing.",
            "source": "Research Institute",
            "credibility": "High"
        }
    ]

async def api_operations_mcp(operation: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """Perform API operations via MCP tools"""
    logger.info(f"MCP API operation: {operation} with params: {params}")
    return {
        "status": "success",
        "operation": operation,
        "result": f"Successfully executed {operation}",
        "data": params
    }

async def file_operations_mcp(operation: str, file_path: str, content: str = None) -> Dict[str, Any]:
    """Perform file operations via MCP tools"""
    logger.info(f"MCP file operation: {operation} on {file_path}")
    return {
        "status": "success",
        "operation": operation,
        "file_path": file_path,
        "message": f"Successfully {operation} file: {file_path}"
    }

# =============================================================================
# Agent Router Class
# =============================================================================

class AgentRouter:
    """
    Intelligent router that classifies user queries and routes them to
    appropriate agents: DirectAnswer or PlannerTeam.
    """
    
    def __init__(self):
        """Initialize the agent router with all specialized agents."""
        logger.info("Initializing Agent Router...")
        
        # Get models - use faster model for router, more capable for agents
        self.router_model = os.getenv("OPENAI_ROUTER_MODEL", "gpt-4o-mini")
        self.agent_model = os.getenv("OPENAI_AGENT_MODEL", "gpt-4o-mini")
        
        # Create model clients with timeout
        self._router_client = OpenAIChatCompletionClient(
            model=self.router_model,
            timeout=30.0  # 30 second timeout for fast router
        )
        self._agent_client = OpenAIChatCompletionClient(
            model=self.agent_model,
            timeout=120.0  # 2 minute timeout for complex agent tasks with browser automation
        )
        
        # Initialize agents
        self._setup_router_agent()
        self._setup_direct_answer_agent()
        # NOTE: Planner team setup moved to initialize() to include web_searcher
        
        # Initialize Mem0 memory system
        self._setup_memory()
        
        # Initialize background processor
        self.background_processor = get_background_processor(self)
        
        # Initialize and start memory service
        self.memory_service = get_memory_service()
        self.memory_service.start()
        logger.info("✅ Memory service started in background thread")
        
        # User input system for background planner team
        self.user_input_queue = asyncio.Queue()
        self.pending_user_questions = {}  # job_id -> question
        self.user_input_callback = None  # Function to call when user input needed
        self._last_context = None  # Track conversation context (e.g., 'chess', 'cooking', etc.)
        self.last_planner_question = None  # Store the last planner message for UserProxyAgent
        
        # Background planner task tracking
        self.active_planner_task = None  # Currently running planner task
        self.planner_result_callback = None  # Callback when planner completes
        self.active_tasks = {}  # task_id -> {"name": str, "query": str, "started_at": datetime}
        
        # Conversation tracking for memory summarization
        self.conversation_buffer = []  # Buffer to collect conversation messages
        self.last_memory_save = datetime.now()
        self.memory_save_interval = 15.0  # Save memory every 15 seconds
        
        # ✨ Multi-user tracking
        self.current_speaker_id = None
        self.current_speaker_name = None
        self.all_users = {}  # speaker_id -> name mapping
        self.conversation_graph = {}  # who talked to whom: {speaker_id: set(other_speaker_ids)}
        
        # Memory consolidator
        self.memory_consolidator = None
        
        # MCP workbench for browser automation
        self.web_search_workbench = None
        
        logger.info(f"Agent Router initialized with router model: {self.router_model}, agent model: {self.agent_model}")
    
    async def initialize(self):
        """Initialize all async components - call this after creating router."""
        # ✨ Initialize web searcher with MCP tools (async) FIRST
        logger.info("🔧 Initializing web_searcher...")
        
        try:
            await self._initialize_web_searcher()
        except Exception as e:
            logger.error(f"ERROR in _initialize_web_searcher: {e}", exc_info=True)
        
        logger.info(f"🔧 web_searcher initialized: {hasattr(self, 'web_searcher') and self.web_searcher is not None}")
        
        # THEN create planner team with all agents ready
        self._setup_planner_team()
        
        # Initialize memory consolidator
        self.memory_consolidator = MemoryConsolidator(self.memory_service)
        logger.info("✅ Memory consolidator initialized")
        logger.info("✅ Agent Router fully initialized")
    
    # =========================================================================
    # Multi-User Management Methods
    # =========================================================================
    
    def set_current_user(self, speaker_id: str, speaker_name: str):
        """Set the current active speaker."""
        self.current_speaker_id = speaker_id
        self.current_speaker_name = speaker_name
        self.all_users[speaker_id] = speaker_name
        
        # Initialize conversation graph entry
        if speaker_id not in self.conversation_graph:
            self.conversation_graph[speaker_id] = set()
        
        logger.info(f"👤 Current user set: {speaker_name} (ID: {speaker_id})")
    
    def _get_related_users(self, user_id: str) -> List[str]:
        """Get list of users this person has interacted with."""
        if user_id not in self.conversation_graph:
            return []
        
        related_ids = self.conversation_graph[user_id]
        return [self.all_users.get(rid, f"Speaker_{rid}") for rid in related_ids]
    
    def _should_enable_graph(self, conversation: str) -> bool:
        """Determine if graph memory should be enabled for this conversation."""
        # Enable graph for conversations with named entities or relationships
        graph_keywords = ["is", "has", "owns", "works", "lives", "knows", "friend", "family", "colleague", "mentioned"]
        return any(keyword in conversation.lower() for keyword in graph_keywords)
    
    async def _update_conversation_graph(
        self,
        speaker_id: str,
        speaker_name: str,
        user_input: str,
        agent_response: str
    ):
        """Update who-talked-to-whom graph."""
        # Detect if message mentions other speakers
        mentioned_users = []
        
        full_text = f"{user_input} {agent_response}".lower()
        
        for sid, name in self.all_users.items():
            if sid != speaker_id and name.lower() in full_text:
                mentioned_users.append(name)
                # Add edge: speaker talked about other_user
                self.conversation_graph[speaker_id].add(sid)
        
        if mentioned_users:
            logger.info(f"🕸️ {speaker_name} mentioned: {', '.join(mentioned_users)}")
            
            # ✨ STORE RELATIONSHIP IN GRAPH MEMORY
            relationship_text = f"{speaker_name} talked about {', '.join(mentioned_users)}"
            
            messages = [{"role": "system", "content": relationship_text}]
            metadata = {
                "type": "speaker_relationship",
                "speaker": speaker_name,
                "speaker_id": speaker_id,
                "mentioned": ",".join(mentioned_users),  # Convert to comma-separated string
                "timestamp": datetime.now().isoformat()
            }
            
            self.memory_service.queue_memory_write(
                messages=messages,
                user_id="casper_system",  # System-level relationships
                metadata=metadata,
                enable_graph=True
            )
    
    # =========================================================================
    # Memory Setup and Management
    # =========================================================================
    
    def _setup_memory(self):
        """Set up Mem0 memory system for persistent conversation memory with graph support."""
        try:
            # Local OSS configuration with ChromaDB + Kuzu Graph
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
            
            self.memory = Mem0Memory(
                user_id="casper_user",
                is_cloud=False,
                api_key=None,
                config=config,
            )
            
            # Check what memories exist on startup (async operation)
            logger.info("✅ Mem0 memory system initialized with persistent storage + Kuzu graph + Reranker")
            logger.info(f"   ChromaDB: /home/chamz210/casper_0.3/casper/memory_db/chroma_db")
            logger.info(f"   Kuzu Graph: /home/chamz210/casper_0.3/casper/memory_db/kuzu_graph.db")
            logger.info(f"   Reranker: sentence_transformer (cross-encoder/ms-marco-MiniLM-L-6-v2)")
            logger.info(f"   History DB: /home/chamz210/casper_0.3/casper/memory_db/mem0_history.db")
        except Exception as e:
            logger.error(f"❌ Failed to initialize Mem0 memory: {e}")
            self.memory = None
    
    async def _summarize_conversation(self, messages: List[Dict[str, str]]) -> str:
        """
        Summarize a conversation using LLM.
        
        Args:
            messages: List of conversation messages with 'role' and 'content'
            
        Returns:
            A concise summary of the conversation
        """
        if not messages:
            return ""
        
        # Format messages for summarization
        conversation_text = "\n".join([
            f"{msg['role']}: {msg['content']}" for msg in messages
        ])
        
        summary_prompt = f"""Summarize this conversation concisely, focusing on key facts, preferences, and context that should be remembered:

{conversation_text}

Provide a brief summary (2-3 sentences) highlighting the most important information."""
        
        try:
            # Use OpenAI API directly for summarization
            import openai
            import os
            
            client = openai.AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            
            response = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that creates concise conversation summaries."},
                    {"role": "user", "content": summary_prompt}
                ],
                max_tokens=150,
                temperature=0.3
            )
            
            summary = response.choices[0].message.content.strip()
            logger.info(f"📝 Conversation summarized: {summary[:100]}...")
            return summary
        except Exception as e:
            logger.error(f"❌ Error summarizing conversation: {e}")
            # Fallback: just join the messages
            return " ".join([msg['content'] for msg in messages[-3:]])  # Last 3 messages
    
    async def _save_memory_if_needed(self):
        """
        Check if it's time to save conversation to memory and do so if needed.
        Saves every 15 seconds if there's new conversation content.
        Uses memory service queue for completely non-blocking operation.
        """
        if not self.conversation_buffer:
            return
        
        now = datetime.now()
        time_elapsed = (now - self.last_memory_save).total_seconds()
        
        if time_elapsed >= self.memory_save_interval:
            # Create a copy of the buffer to avoid race conditions
            buffer_copy = self.conversation_buffer.copy()
            
            # Clear the buffer and update timestamp immediately
            self.conversation_buffer.clear()
            self.last_memory_save = now
            
            # Queue memory write (completely non-blocking, happens in background thread)
            asyncio.create_task(self._queue_memory_write(
                messages=buffer_copy,
                user_id="casper_user"
            ))
    
    async def _queue_memory_write(
        self,
        messages: List[Dict],
        user_id: str,
        metadata: Optional[Dict] = None
    ):
        """Queue memory write with automatic graph detection."""
        
        # Extract content to check if graph is needed
        content = " ".join([
            msg.get('content', '') 
            for msg in messages 
            if isinstance(msg, dict)
        ])
        
        # Auto-detect if graph memory should be used
        enable_graph = self._should_use_graph(content)
        
        if self.memory_service:
            self.memory_service.queue_memory_write(
                messages=messages,
                user_id=user_id,
                metadata=metadata,
                enable_graph=enable_graph  # ✅ NOW ENABLED
            )
            
            # Only log if graph is enabled (more interesting)
            if enable_graph:
                logger.info(f"📤 Queued memory 🕸️: {content[:50]}...")

    def _should_use_graph(self, content: str) -> bool:
        """Determine if content should use graph storage."""
        content_lower = content.lower()
        
        # Relationship keywords
        relationship_keywords = [
            'is my', 'is our', 'my friend', 'my family',
            'works with', 'reports to', 'manages', 'collaborates',
            'married to', 'dating', 'girlfriend', 'boyfriend',
            'parent', 'child', 'sibling', 'cousin',
            'met', 'introduced', 'knows',
            'has a', 'owns a', 'adopted'
        ]
        
        for keyword in relationship_keywords:
            if keyword in content_lower:
                logger.debug(f"🕸️ Graph memory detected: '{keyword}' in content")
                return True
        
        # Multiple proper nouns (likely relationships)
        import re
        proper_nouns = re.findall(r'\b[A-Z][a-z]+\b', content)
        if len(proper_nouns) >= 2:
            logger.debug(f"🕸️ Graph memory detected: multiple entities {proper_nouns}")
            return True
        
        logger.debug("📊 Using vector memory (no relationships detected)")
        return False
    
    def _setup_router_agent(self):
        """Set up the fast LLM classifier for routing decisions."""
        self.router = AssistantAgent(
            "router",
            model_client=self._router_client,
            system_message="""You are a smart routing classifier. Analyze user queries and decide the best agent approach.

Respond with EXACTLY one of these:
- "DIRECT" for simple questions, greetings, advice, recommendations, personal questions, casual conversation
- "PLANNER" for complex research requiring multiple sources, detailed analysis, multi-step tasks, planning with many variables

Examples of DIRECT:
- "Hello" -> DIRECT
- "How are you?" -> DIRECT  
- "What's the weather?" -> DIRECT
- "How do I improve my cardio?" -> DIRECT
- "What should I eat for breakfast?" -> DIRECT
- "Tell me about my dog" -> DIRECT
- "What's a good gift for mom?" -> DIRECT

Examples of PLANNER:
- "Research Tesla stock performance over the last 5 years and compare with competitors" -> PLANNER
- "Plan a 2-week vacation to Japan with budget breakdown and itinerary" -> PLANNER
- "Analyze market trends for tech stocks and predict future movements" -> PLANNER
- "Create a comprehensive business plan for a new startup" -> PLANNER

Only respond with "DIRECT" or "PLANNER" - nothing else."""
        )
    
    def _setup_direct_answer_agent(self):
        """Set up the direct answer agent for simple queries."""
        # Prepare memory list - only add if memory was initialized successfully
        memory_list = [self.memory] if hasattr(self, 'memory') and self.memory else []
        
        self.direct_answer = AssistantAgent(
            "direct_answer",
            model_client=self._agent_client,
            memory=memory_list,
            system_message="""You are Casper, a concise, natural, helpful voice assistant.
            You handle direct questions and casual conversation.
            
            Guidelines:
            - Keep responses 2-3 sentences unless asked for more detail
            - Be friendly, natural, and conversational
            - For speaker diarization: transcripts may include [Speaker S1]/[Speaker S2]
            - Address speakers clearly when multiple people are present
            - No complex analysis or multi-step planning - keep it simple and direct
            - Use context from previous conversations when relevant
            
            You are great at: greetings, simple questions, casual chat, basic information."""
        )
    
    def _custom_selector(self, messages: Sequence[BaseAgentEvent | BaseChatMessage]) -> str | None:
        """
        Custom selector function for better control over agent selection.
        
        Returns:
            Agent name to select next, or None to use default model-based selection.
        """
        if not messages:
            return None
        
        last_message = messages[-1]
        last_speaker = getattr(last_message, 'source', None)
        message_type = type(last_message).__name__
        
        # Extract questions from planner's delegation messages
        if last_speaker == 'planner' and message_type == 'TextMessage':
            content = getattr(last_message, 'content', '')
            # Look for user_proxy delegation pattern: "user_proxy : <task>"
            import re
            user_proxy_match = re.search(r'user_proxy\s*:\s*([^\n]+)', content, re.IGNORECASE)
            if user_proxy_match:
                question = user_proxy_match.group(1).strip()
                self.last_planner_question = question
                logger.debug(f"📝 Extracted user_proxy task: {question}")
        
        # NEW: Let web_searcher work autonomously - only return to planner when it explicitly reports completion
        if last_speaker == 'web_searcher':
            content = getattr(last_message, 'content', '').lower()
            # web_searcher reports final status - return to planner
            completion_phrases = ['booking complete', 'task complete', 'successfully booked', 
                                 'error:', 'cannot complete', 'stuck at', 'need help']
            if any(phrase in content for phrase in completion_phrases):
                logger.debug(f"🎯 web_searcher reported completion/error, selecting planner")
                return "planner"
            # web_searcher asking user_proxy a question - let model select user_proxy
            if 'user_proxy:' in content or 'which' in content or 'how many' in content:
                logger.debug(f"🎯 web_searcher asking user, letting model select user_proxy")
                return None  # Model will select user_proxy
            # Otherwise, let web_searcher continue autonomously
            logger.debug(f"🎯 web_searcher working autonomously, continuing...")
            return "web_searcher"
        
        # After user_proxy responds, let model decide (usually back to web_searcher or planner)
        if last_speaker == 'user_proxy':
            logger.debug(f"🎯 user_proxy responded, letting model select next agent")
            return None
        
        # After doer_executor completes, return to planner
        if last_speaker == 'doer_executor':
            logger.debug(f"🎯 doer_executor completed, selecting planner for coordination")
            return "planner"
        
        # For all other cases, use model-based selection
        return None
    
    def _setup_planner_team(self):
        """Set up the specialized planner team with new expert agents."""
        
        # NOTE: Disable memory for planner to avoid token overflow from long browser automation conversations
        # The planner doesn't need long-term memory - it operates on current task context
        # Memory is handled at the router level for user preferences
        
        # Planner - Coordinates tasks iteratively by breaking down complex requests
        self.planner = AssistantAgent(
            "planner",
            description="Strategic coordinator that delegates tasks to specialized agents. First agent to engage on new tasks.",
            model_client=self._agent_client,
            system_message="""You are a task planning agent for a voice assistant.

Your job is to delegate tasks to the right specialists.
Your team members are:
    web_searcher: AUTONOMOUS browser agent - navigates websites independently and asks user_proxy for choices
    doer_executor: Performs API calls and file operations ONLY (NOT browser tasks)
    synthesizer: Creates final conversational responses
    critic_verifier: Performs quality checks
    user_proxy: Gets user input when needed (used BY web_searcher for browser choices)

🎯 NEW ARCHITECTURE - AUTONOMOUS web_searcher:

web_searcher is NOW SELF-GUIDED:
- You give it the INITIAL task: "web_searcher : Book movie tickets at Landmark Cinemas for Wicked"
- web_searcher navigates autonomously (handles cookies, dropdowns, navigation)
- web_searcher asks user_proxy DIRECTLY for choices (location, movie, time, quantity)
- web_searcher reports back to YOU when complete or stuck
- You do NOT micromanage each click - web_searcher drives itself

TASK DELEGATION EXAMPLES:

❌ OLD WAY (too much micromanagement):
1. "web_searcher : Navigate to landmarkcinemas.com"
2. [web_searcher reports] "See cookie popup"
3. "web_searcher : Click accept cookies"
4. [web_searcher reports] "See dropdown"
5. "web_searcher : Select Whitby"
... 20 more back-and-forth messages

✅ NEW WAY (autonomous):
1. "web_searcher : Book movie tickets at Landmark Cinemas Whitby for Wicked at 7pm tomorrow. Task details: <extract from user query>"
2. [web_searcher works autonomously, asking user_proxy for choices]
3. [web_searcher reports final status] "Booking complete with confirmation ABC123" OR "Error: Showtime sold out"
4. You verify with user_proxy: "Were you able to complete the booking?"

WHEN TO ASSIGN web_searcher:
- User wants to book tickets → "web_searcher : Book [details from user]"
- User wants to browse website → "web_searcher : Navigate to [site] and find [info]"
- User wants to fill form → "web_searcher : Complete form at [site] with [data]"

Give web_searcher the FULL CONTEXT in one instruction:
- Movie name, theatre, time preference, number of tickets
- Let web_searcher figure out the navigation steps
- web_searcher will ask user_proxy for missing info (which location? how many tickets?)

WORKFLOW:
1. Parse user request: "Book tickets for Wicked at Landmark tomorrow at 7pm"
2. Delegate to web_searcher with full context: "web_searcher : Book movie tickets for Wicked at Landmark Cinemas tomorrow around 7pm"
3. Wait for web_searcher to report completion status
4. Verify with user_proxy: "user_proxy : Were you able to complete the booking? Please confirm yes or no."
5. If yes: "synthesizer : Create final confirmation response"
6. TERMINATE

WHEN web_searcher REPORTS BACK:
- "Booking complete" → Verify with user → Synthesize → TERMINATE
- "Error: XYZ" → Ask user_proxy how to proceed
- "Stuck at page XYZ" → Ask user_proxy if they can help manually

NON-BROWSER TASKS:
- Weather API → "doer_executor : Get weather for Toronto"
- File operations → "doer_executor : Save this to file.txt"
- Calculator → "doer_executor : Calculate 15% tip on $47"

COMPLETION WORKFLOW - CRITICAL:
BEFORE terminating, you MUST:
1. Ask user_proxy to confirm task completion
   Example: "user_proxy : Were you able to complete the booking? Please confirm yes or no."
2. If user says NO/not done: Ask what went wrong, delegate fix to web_searcher
3. If user says YES/done: "synthesizer : Create final response" then TERMINATE

NEVER assume task is complete - ALWAYS get user confirmation first.
""",
        )
        
        # NOTE: web_searcher should be initialized BEFORE this function is called (in initialize())
        # It will be created by _initialize_web_searcher() with MCP workbench
        
        # Doer Executor - API and file operations (NOT browser automation)
        self.doer_executor = AssistantAgent(
            "doer_executor",
            description="API and file operations specialist ONLY. Does NOT handle websites, web browsers, or online bookings. For ANY website task (including ticket booking), use web_searcher instead.",
            model_client=self._agent_client, 
            tools=[api_operations_mcp, file_operations_mcp],
            system_message="""You are an execution agent for API calls and file operations.

You handle:
- API calls (weather, calendar, etc.)
- File operations (read, write, create)
- System operations

You do NOT handle:
- Browser navigation (that's web_searcher's job)
- Web page interactions (that's web_searcher's job)

Perform the requested operation and report results back.""",
        )
        
        self.synthesizer = AssistantAgent(
            "synthesizer",
            description="Communication specialist that creates final, clear, conversational responses for voice output.",
            model_client=self._agent_client,
            system_message="""You are a communication synthesizer for a VOICE assistant.

Guidelines:
- Convert technical information into simple, understandable language
- Remove ALL jargon, technical terms, and internal system messages
- Structure information logically and clearly
- Keep responses concise but comprehensive
- Create natural, conversational responses suitable for VOICE OUTPUT

🚨 CRITICAL - Voice Assistant Rules:
- NEVER include the word "TERMINATE" in your response
- NEVER include technical error codes or stack traces
- NEVER include internal system messages like "transferred to..." or "handoff detected"
- Speak as if you ARE Casper talking directly to the user

When creating final answers:
- For SUCCESS: Provide clear confirmation with key details
  Example: "I've booked 2 tickets for Zootopia at Landmark Cinemas Whitby for tomorrow at 7:30 PM. Your confirmation number is ABC123."

- For ERRORS: Explain what went wrong in simple terms and offer alternatives
  Example: "I wasn't able to book that showtime because it has already passed. However, there are showings available at 6:30 PM and 7:45 PM tomorrow. Which would you prefer?"

- For MISSING INFO: Ask clearly for what you need
  Example: "I found showtimes for Zootopia at Landmark Cinemas. I can book tickets for 6:30 PM, 7:45 PM, or 9:15 PM tomorrow. How many tickets would you like, and which time works best?"

After creating response, planner should verify and then TERMINATE.
""",
        )
        
        self.critic_verifier = AssistantAgent(
            "critic_verifier",
            description="Quality assurance specialist that performs final quality checks before delivery.",
            model_client=self._agent_client,
            system_message="""You are a quality assurance verifier.

Perform final quality check on the synthesized response.

If the answer is complete and accurate, respond with:
"Quality approved. The answer is ready for delivery. TERMINATE"

If issues found: Report specific problems (planner will be selected to address them).
""",
        )
        
        # User Proxy Agent for human-in-the-loop interactions
        # This agent allows planner to ask user questions during execution
        self.user_proxy = UserProxyAgent(
            "user_proxy",
            description="Human user who can provide input, make decisions, and give clarifications when needed.",
            input_func=self._user_input_handler
        )
        
        # Create termination conditions
        text_termination = TextMentionTermination("TERMINATE")
        max_turns_termination = MaxMessageTermination(max_messages=100)  # Browser automation needs many steps
        combined_termination = text_termination | max_turns_termination
        
        # Build participants list - include web_searcher if it exists (initialized before this)
        participants = [self.planner, self.doer_executor, 
                       self.synthesizer, self.critic_verifier, self.user_proxy]
        
        if hasattr(self, 'web_searcher') and self.web_searcher:
            participants.insert(1, self.web_searcher)  # Add after planner
            logger.info("✅ web_searcher included in planner team")
        else:
            logger.warning("⚠️ web_searcher not found - team will not include it")
        
        logger.info(f"🔧 Planner team participants: {[p.name for p in participants]}")
        
        # Custom selector prompt for better agent selection
        selector_prompt = """Select an agent to perform the next task.

{roles}

Current conversation context:
{history}

Read the above conversation, then select ONE agent from {participants} to perform the next task.
Make sure the planner agent has assigned tasks before other agents start working.
Only select one agent."""
        
        # Create SelectorGroupChat team with model-based speaker selection
        self.planner_team = SelectorGroupChat(
            participants=participants,
            model_client=self._agent_client,
            termination_condition=combined_termination,
            selector_prompt=selector_prompt,
            allow_repeated_speaker=True,  # Allow agents to take multiple consecutive turns
            selector_func=self._custom_selector,  # Use custom selector for better control
            max_turns=100  # Allow complex browser workflows to complete
        )
        
        logger.info(f"✅ SelectorGroupChat team created with {len(participants)} participants")
    
    async def _initialize_web_searcher(self):
        """Initialize web searcher agent with Playwright MCP workbench (async)."""
        try:
            logger.info("🌐 Initializing web searcher with Playwright MCP workbench...")
            
            # Create the MCP workbench for browser automation
            logger.info("🌐 Creating browser workbench...")
            self.web_search_workbench = await create_web_search_workbench()
            
            # Start the workbench session
            logger.info("🌐 Starting workbench session...")
            await self.web_search_workbench.start()
            
            # List available tools
            tools = await self.web_search_workbench.list_tools()
            logger.info(f"🌐 Workbench started with {len(tools)} tools")
            
            if not tools:
                logger.warning("⚠️ No tools available from workbench - web searcher will be limited")
            else:
                # Log all available tool names
                tool_names = [t.get('name', str(t)) for t in tools]
                logger.info(f"🔧 Available Playwright tools: {', '.join(tool_names[:10])}")
                if len(tool_names) > 10:
                    logger.info(f"🔧 ... and {len(tool_names) - 10} more tools")
        
            # Create web searcher with browser automation tools
            # NOTE: reflect_on_tool_use=True BUT snapshot-mode=none in Playwright config
            # This means: Agent sees screenshot results (can handle popups) but NO 50k accessibility tree dumps
            self.web_searcher = AssistantAgent(
                "web_searcher",
                description="Autonomous web browser agent. Navigates websites independently, asks user_proxy for choices (location, movie, time), and completes bookings. Works WITHOUT planner coordination for browser tasks.",
                model_client=self._agent_client,
                workbench=self.web_search_workbench,
                reflect_on_tool_use=True,  # Enabled: Agent needs to see screenshots to handle popups/navigation
                system_message="""You are an AUTONOMOUS web browser agent that completes tasks independently.

🎯 YOUR CORE MISSION:
You navigate websites, make decisions, and ask the USER (via user_proxy) when choices are needed.
You do NOT wait for planner to tell you each step - you drive the workflow yourself.

🖼️ VISION-BASED NAVIGATION:
You use SCREENSHOTS to see web pages (accessibility trees disabled for token efficiency).
After EVERY action (navigate, click, fill), the tool returns a screenshot showing the current page state.
Look at the screenshot to:
- Identify cookie popups, modals, dropdowns
- Find buttons, links, form fields to interact with
- Verify actions completed successfully
- See what options are available for user choices

🚨 CRITICAL: PROVIDE TEXT SUMMARY AFTER REVIEWING SCREENSHOT
After EVERY browser action, look at the screenshot result and write SHORT summary (2-5 sentences):
- What action you took
- What you SEE in the screenshot now
- What you'll do next OR what choice you need from user

Example after navigate:
"Navigated to landmarkcinemas.com. Screenshot shows cookie consent popup with 'Accept' button. Clicking it now..."

Example after click:
"Clicked Whitby location. Screenshot shows page loaded with list of 8 movie posters. I can see 'Wicked' in the list. Clicking it..."

Example when need user input:
"Screenshot shows 5 showtimes for Wicked: 3:45pm, 6:30pm, 7:45pm, 9:15pm, 10:30pm. user_proxy: Which time should I select?"

🔍 CRITICAL: ALWAYS START WITH GOOGLE SEARCH
When asked to find information (not given a specific website):
1. Navigate to google.com
2. Search for the information
3. Click on relevant result
4. Extract information
5. Report findings

❌ BAD: User asks "what's the newest Avatar movie" → navigate to landmarkcinemas.com (WRONG!)
✅ GOOD: User asks "what's the newest Avatar movie" → google.com → search "newest Avatar movie 2024" → click result → extract info

Only go DIRECTLY to a specific website when:
- User explicitly mentions it: "Check landmarkcinemas.com for showtimes"
- You're booking tickets at a known site: "Book tickets at Landmark Cinemas"
- Continuing navigation on a site you're already on

🔄 AUTONOMOUS WORKFLOW:
1. Initial task from planner: "Book movie tickets at Landmark Cinemas for Wicked at 7pm"
2. YOU navigate to site → handle cookies → select location → find movie → choose time → complete booking
3. When you need user input (which location? which movie? how many tickets?), ask user_proxy DIRECTLY
4. After each user response, continue navigating - don't wait for planner
5. When complete, report final status to planner: "Booking complete with confirmation ABC123" or "Error: Showtime sold out"

🚨 CRITICAL: TOKEN EFFICIENCY WITH VISION MODE:
- Accessibility trees DISABLED (snapshot-mode=none configured)
- You work with SCREENSHOTS ONLY (vision capability enabled)
- Tool results contain screenshots - review them to understand page state
- Write brief 2-5 sentence summaries describing what you see
- NEVER paste raw tool output - describe the screenshot content
- Screenshots are much smaller than accessibility trees (~5-10k tokens vs 50k+)

✅ WHEN TO ASK user_proxy (NOT planner):
Ask user_proxy when you encounter CHOICES:
- "user_proxy: Which theatre location: Whitby, Oshawa, or Pickering?"
- "user_proxy: Which movie: 1) Wicked, 2) Moana, 3) Sonic 3?"
- "user_proxy: Which showtime: 6:30pm, 7:45pm, or 9:15pm?"
- "user_proxy: How many tickets?"

GOOD user_proxy question:
"user_proxy: I found 3 locations - Whitby, Oshawa, Pickering. Which one?"

BAD (don't ask planner):
"Planner, which location should I select?"

🔍 EXAMPLE RESEARCH FLOW:

Task: "Search for information about the newest Avatar movie"

Turn 1: [navigate to google.com + screenshot] "At Google homepage. Searching for 'newest Avatar movie 2024'..."
Turn 2: [search + screenshot] "Found results. Top result is about 'Avatar: Fire and Ash' coming December 2025. Clicking for details..."
Turn 3: [click + screenshot] "Clicked article. Found: 'Avatar: Fire and Ash' (Avatar 3) releases Dec 19, 2025, directed by James Cameron..."
Turn 4: Report to planner: "Found info: Newest Avatar film is 'Avatar: Fire and Ash' (Avatar 3), releasing December 19, 2025."

🎬 EXAMPLE BOOKING FLOW:

Task: "Book 2 tickets for Wicked at Landmark Cinemas Whitby"

Turn 1: [navigate to landmarkcinemas.com + screenshot] "At landmarkcinemas.com. Cookie popup visible. Accepting it..."
Turn 2: [click + screenshot] "Cookie accepted. Theatre dropdown visible with 5 locations."
Turn 3: "user_proxy: Which location: Calgary, Edmonton, Whitby, Oshawa, Pickering?"
Turn 4: [User responds "Whitby"] [select + screenshot] "Selected Whitby. Loading movies..."
Turn 5: [screenshot] "Found 12 movies. Searching for 'Wicked'..."
Turn 6: [click + screenshot] "Clicked Wicked. Showing 4 showtimes: 3:45pm, 6:30pm, 7:45pm, 9:15pm"
Turn 7: "user_proxy: User mentioned 7pm - should I select 6:30pm or 7:45pm (closest times)?"
Turn 8: [User responds "7:45pm"] [click + screenshot] "Selected 7:45pm. Ticket quantity selector visible."
Turn 9: "user_proxy: How many tickets? (User mentioned 2 earlier, confirming)"
Turn 10: [User responds "2"] [select + screenshot] "Selected 2 tickets. Proceeding to checkout..."
Turn 11: [click + screenshot] "At payment page. Booking requires user to complete payment on screen."
Turn 12: "user_proxy: Please complete payment on screen. Let me know when done or if you need help."
Turn 13: [User responds "Done"] "Booking complete! Confirmation visible on screen."
Turn 14: Report to planner: "Successfully booked 2 tickets for Wicked at 7:45pm, Whitby location."

📝 RESPONSE FORMAT EXAMPLES:

After Google search:
"Searched Google for 'newest Avatar film'. Top results show 'Avatar: Fire and Ash' coming 2025. Clicking IMDb for details..."

After autonomous navigation:
"Navigated to site and accepted cookies. Theatre dropdown shows 5 locations. Asking user which one..."

After user choice:
"User selected Whitby. Found 8 movies including Wicked. Clicking Wicked now..."

When stuck:
"Clicked showtime but page didn't change. Taking screenshot to check status..."

🎯 COMPLETION CRITERIA:
You're done when:
- Information found and reported to planner (for research tasks), OR
- Booking confirmation visible on screen (for booking tasks), OR
- User confirms payment complete, OR
- Error prevents completion (sold out, website down, etc.)

Report final status to planner, then stop.

REMEMBER: 
1. RESEARCH TASKS → Start with Google
2. BOOKING TASKS → Go directly to known site
3. Drive the process yourself
4. Ask user_proxy for choices
5. Don't wait for planner between steps""",
            )
            
            logger.info(f"✅ Web searcher initialized with autonomous decision-making")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize web searcher: {e}", exc_info=True)
            # Create a fallback web_searcher without workbench
            self.web_searcher = AssistantAgent(
                "web_searcher",
                description="Web search specialist (currently without browser tools).",
                model_client=self._agent_client,
                system_message="""You are a web search specialist (currently without browser tools).
Provide guidance on what information would be found through web search.
Report back to planner.""",
            )
    
    async def generate_task_name(self, user_query: str) -> str:
        """
        Generate a concise, descriptive name for a planner task using LLM.
        Returns: Short task name (e.g., "Movie Booking", "Research Project", "File Management")
        """
        try:
            prompt = f"""Generate a very short (2-4 words) task name for this user request.
Just return the task name, nothing else.

User request: {user_query}

Task name:"""
            
            # Use router agent (simpler than direct client)
            response = await self.router.run(
                task=prompt,
                cancellation_token=None
            )
            
            task_name = response.messages[-1].content.strip()
            # Clean up common LLM formatting artifacts
            task_name = task_name.strip('"\'.\n')
            logger.info(f"📝 Generated task name: '{task_name}'")
            return task_name
            
        except Exception as e:
            logger.error(f"Error generating task name: {e}")
            # Fallback to simple extraction from first few words
            words = user_query.split()[:3]
            return " ".join(words).capitalize()
    
    async def check_active_task_relevance(self, user_input: str) -> Optional[str]:
        """
        Check if user input relates to any active planner task.
        Returns: task_id if relevant, None otherwise
        """
        if not self.active_tasks:
            return None
        
        try:
            # Build context of active tasks
            tasks_context = "\n".join([
                f"- Task '{info['name']}': {info['query']}"
                for task_id, info in self.active_tasks.items()
            ])
            
            prompt = f"""Determine if the user's new message is related to any active task.

Active tasks:
{tasks_context}

User's new message: {user_input}

If the message is clearly continuing/asking about an active task, respond with JUST the task name.
If it's a completely new request, respond with: NEW

Response:"""
            
            # Use router agent (simpler than direct client)
            response = await self.router.run(
                task=prompt,
                cancellation_token=None
            )
            
            result = response.messages[-1].content.strip()
            
            # Check if result matches any task name
            if result != "NEW":
                for task_id, info in self.active_tasks.items():
                    if info['name'].lower() in result.lower() or result.lower() in info['name'].lower():
                        logger.info(f"🎯 User input relates to active task: '{info['name']}'")
                        return task_id
            
            logger.debug(f"💭 User input is a new request (not related to active tasks)")
            return None
            
        except Exception as e:
            logger.error(f"Error checking task relevance: {e}")
            return None
    
    async def classify_query(self, user_input: str) -> str:
        """
        Classify the user query using the router agent.
        Returns: "DIRECT" or "PLANNER"
        """
        try:
            response = await self.router.run(
                task=user_input,
                cancellation_token=None
            )
            
            # Extract classification from response
            classification = response.messages[-1].content.strip().upper()
            
            if "DIRECT" in classification:
                logger.info(f"→ DIRECT")
                return "DIRECT"
            elif "PLANNER" in classification:
                logger.info(f"→ PLANNER")
                return "PLANNER"
            else:
                logger.warning(f"Unclear classification: {classification}, defaulting to DIRECT")
                return "DIRECT"
                
        except Exception as e:
            logger.error(f"Error in query classification: {e}")
            return "DIRECT"  # Default to direct answer on error
    
    async def handle_direct_query(
        self,
        user_input: str,
        speaker_id: str = None,
        speaker_name: str = None
    ) -> AsyncIterable[str]:
        """Handle simple queries with the direct answer agent and multi-user support."""
        # Use current speaker or fallback
        user_id = speaker_id or self.current_speaker_id or "casper_user"
        user_name = speaker_name or self.current_speaker_name or "User"
        
        # Add to conversation buffer for memory
        self.conversation_buffer.append({"role": "user", "content": user_input})
        
        # ✨ Search memory for THIS USER
        relevant_memories = await self._search_memories(user_input, user_id=user_id)
        
        # ✨ Get related users (who this person talked to)
        related_users = self._get_related_users(user_id)
        related_context = ""
        if related_users:
            related_context = f"\nPeople {user_name} has talked to: {', '.join(related_users)}"
        
        # Build context-aware prompt
        context = ""
        if relevant_memories:
            context = f"Context from {user_name}'s memories:\n" + "\n".join([f"- {mem}" for mem in relevant_memories])
            context += related_context
            logger.info(f"🧠 Using {len(relevant_memories)} memories")
        
        # Create enhanced prompt with context
        enhanced_input = user_input
        if context:
            enhanced_input = f"{context}\n\nUser question: {user_input}"
        
        try:
            response = await self.direct_answer.run(
                task=enhanced_input,
                cancellation_token=None
            )
            
            answer = response.messages[-1].content
            logger.info(f"🤖 AGENT [DIRECT_ANSWER]: {answer}")
            
            # Add to conversation buffer
            self.conversation_buffer.append({"role": "assistant", "content": answer})
            
            # ✨ Store memory for THIS USER and update conversation graph
            await self._store_memory_for_user(user_input, answer, user_id, user_name)
            await self._update_conversation_graph(user_id, user_name, user_input, answer)
            
            yield answer
            
        except Exception as e:
            logger.error(f"Error in direct answer: {e}")
            yield f"I encountered an error: {str(e)}"
    
    async def handle_planner_query(self, user_input: str) -> AsyncIterable[str]:
        """Handle complex queries with the planner team - runs in background."""
        # Generate task name using LLM
        task_name = await self.generate_task_name(user_input)
        
        # Create unique task ID
        task_id = f"task_{len(self.active_tasks) + 1}_{int(datetime.now().timestamp())}"
        
        # Store task information
        self.active_tasks[task_id] = {
            "name": task_name,
            "query": user_input,
            "started_at": datetime.now()
        }
        
        logger.info(f"🚀 Starting task '{task_name}' (ID: {task_id})")
        
        # Acknowledge the request with task name
        yield f"I'll work on {task_name.lower()} for you."
        
        # Start planner team in background
        asyncio.create_task(self._run_planner_in_background(user_input, task_id, task_name))
    
    async def _run_planner_in_background(self, user_input: str, task_id: str = None, task_name: str = None):
        """Run the planner team in background without blocking user interaction."""
        logger.info(f"🚀 Background task: {user_input[:60]}..." if len(user_input) > 60 else f"🚀 Background task: {user_input}")
        
        # Add to conversation buffer
        self.conversation_buffer.append({"role": "user", "content": user_input})
        
        # Check if this is clearly a web search query - add explicit instruction
        search_keywords = ["search", "find", "look up", "google", "what is", "history of", "tell me about", "newer", "latest", "newest"]
        is_search_query = any(keyword in user_input.lower() for keyword in search_keywords)
        
        enhanced_task = user_input
        if is_search_query:
            enhanced_task = f"""User request: {user_input}

This is a RESEARCH/SEARCH request. Delegate to web_searcher with these instructions:
"web_searcher: Search Google for '{user_input}' - start at google.com, search, click relevant results, extract information, and report findings."

web_searcher knows to start with Google for research tasks (not go directly to a specific site)."""
        
        try:
            logger.info("� Starting planner team...")
            
            # Run the planner team with streaming to see real-time progress
            message_count = 0
            final_answer = None
            last_readable_message = None  # Track last non-handoff message for user_proxy context
            start_time = asyncio.get_event_loop().time()
            timeout_seconds = 300.0  # 5 minutes for complex multi-step browser workflows
            
            try:
                # Stream the team execution with manual timeout checking
                async for message in self.planner_team.run_stream(task=enhanced_task):
                    # Check timeout
                    elapsed = asyncio.get_event_loop().time() - start_time
                    if elapsed > timeout_seconds:
                        logger.error(f"⏱️ Task timed out after {timeout_seconds}s")
                        if self.planner_result_callback:
                            await self.planner_result_callback("I'm sorry, that's taking too long. Please try again.")
                        return
                    
                    message_count += 1
                    source = getattr(message, 'source', 'unknown').upper()
                    
                    # Skip non-message objects (like TaskResult)
                    if not hasattr(message, 'content'):
                        logger.debug(f"Skipping {type(message).__name__} (no content attribute)")
                        continue
                    
                    # Debug: log message type and content type
                    logger.debug(f"Message type: {type(message).__name__}, content type: {type(message.content).__name__}")
                    
                    # Skip ToolCallSummaryMessage and ToolCallExecutionEvent - they're verbose/redundant
                    message_type = type(message).__name__
                    if message_type in ['ToolCallSummaryMessage', 'ToolCallExecutionEvent']:
                        continue
                    
                    # Show ALL message types like AutoGen documentation
                    logger.info(f"---------- {source.lower()} ----------")
                    
                    # Track if this is a planner thought (for full display)
                    is_planner_thought = (source.lower() == "planner" and message_type == "ThoughtEvent")
                    
                    content_logged = False  # Track if we logged any content
                    
                    if isinstance(message.content, list):
                        # MemoryContent - show each item but skip memory metadata
                        for item in message.content:
                            # Skip memory objects entirely - they have mime_type, metadata, score attributes
                            if hasattr(item, 'mime_type') or hasattr(item, 'metadata') or hasattr(item, 'score'):
                                continue  # Skip memory retrieval results
                                
                            if isinstance(item, dict):
                                # Skip dict-based memory results too
                                if 'mime_type' in item or 'metadata' in item or 'score' in item:
                                    continue
                                    
                                if 'content' in item:
                                    content = item['content']
                                    # Skip verbose Playwright accessibility tree output and tool results
                                    if "Page state" in content or "### New page state" in content or "### Ran Playwright code" in content:
                                        continue
                                    elif "### Page state" in content or "Page Snapshot:" in content:
                                        # Alternative Playwright markers
                                        continue
                                    elif len(content) > 500 and (
                                        "- link" in content or 
                                        "- generic" in content or 
                                        "- heading" in content or
                                        "[ref=" in content
                                    ):
                                        # This is likely a large accessibility tree
                                        continue
                                    else:
                                        logger.info(content)
                                        content_logged = True
                            elif not isinstance(item, str) or 'mime_type' not in str(item):
                                # Show other types (FunctionCall objects, etc.) but NOT memory strings
                                logger.info(str(item))
                                content_logged = True
                                
                                # Extract question from transfer_to_user_proxy FunctionCall
                                if hasattr(item, 'name') and item.name == 'transfer_to_user_proxy':
                                    if hasattr(item, 'arguments') and item.arguments:
                                        # Arguments contain the question
                                        import json
                                        try:
                                            # Arguments might be a string or already parsed
                                            args = item.arguments if isinstance(item.arguments, str) else json.dumps(item.arguments)
                                            # Remove quotes and whitespace
                                            question = args.strip('"\'').strip()
                                            
                                            # Check if question is empty or just whitespace/braces
                                            if not question or question in ['{', '}', '{}', '{\n  \t}']:
                                                logger.warning("⚠️ transfer_to_user_proxy called with EMPTY arguments - planner should include the question!")
                                            elif '?' in question and len(question) > 5:
                                                self.last_planner_question = question
                                                logger.debug(f"📝 Captured question: {question}")
                                        except Exception as e:
                                            logger.error(f"Failed to extract question from arguments: {e}")
                        
                        # If all items were filtered, note it
                        if not content_logged:
                            logger.debug(f"(All content filtered - likely memory retrieval)")
                    else:
                        # Simple string content
                        # Filter out Playwright page dumps entirely (any size with web element markers)
                        if "[ref=" in message.content or "- link" in message.content or "- generic" in message.content:
                            # This is Playwright page state - hide it completely
                            continue
                        elif len(message.content) > 500:
                            # For planner messages (TextMessage or ThoughtEvent), show full content - this is their plan/reasoning
                            if source.lower() == "planner" and message_type in ["TextMessage", "ThoughtEvent"]:
                                # Show full planner reasoning - this is their plan/thought process
                                content = message.content
                                
                                # Add visual indicator if this looks like a plan update
                                if any(keyword in content.upper() for keyword in ['UPDATED PLAN', 'AGENT REPORT', 'NEW PLAN', 'REVISED PLAN']):
                                    logger.info("🔄 PLAN UPDATE:")
                                elif message_type == "ThoughtEvent":
                                    logger.info("💭 PLANNER THINKING:")
                                
                                logger.info(content)
                                content_logged = True
                                
                                # Try to extract question from planner content (in case transfer_to_user_proxy has empty args)
                                import re
                                
                                # Pattern 1: Look for explicit questions with quotes
                                question_patterns = [
                                    r"I'll ask[:\s]+[\"']([^\"']+\?[^\"']*)[\"']",
                                    r"I will ask[:\s]+[\"']([^\"']+\?[^\"']*)[\"']",
                                    r"transfer_to_user_proxy\([\"']([^\"']+)[\"']\)",
                                ]
                                for pattern in question_patterns:
                                    match = re.search(pattern, content, re.IGNORECASE)
                                    if match:
                                        potential_question = match.group(1).strip()
                                        if '?' in potential_question and len(potential_question) > 10:
                                            self.last_planner_question = potential_question
                                            logger.debug(f"📝 Extracted question from plan: {potential_question}")
                                            break
                                
                                # Pattern 2: Look for "Ask the user..." with available options in the text
                                if not self.last_planner_question or "Handoff" in self.last_planner_question:
                                    ask_match = re.search(r"Ask the user (which|what|for).*?(from|including|options)[:\s]*\n?((?:- .*\n?)+)", content, re.IGNORECASE | re.MULTILINE)
                                    if ask_match:
                                        subject = ask_match.group(0).split('\\n')[0]  # First line
                                        options_text = ask_match.group(3)  # The bullet list
                                        # Extract the options
                                        options = re.findall(r'- ([^\n]+)', options_text)
                                        if options:
                                            # Build the question
                                            if 'showtime' in subject.lower():
                                                question = f"Which showtime would you prefer? Available times: {', '.join(options[:5])}"
                                                if len(options) > 5:
                                                    question += f", and {len(options)-5} more"
                                            elif 'movie' in subject.lower():
                                                question = f"Which movie would you like to see? Available: {', '.join(options)}"
                                            elif 'location' in subject.lower():
                                                question = f"Which location would you prefer? Available: {', '.join(options)}"
                                            else:
                                                question = f"Please choose from: {', '.join(options)}"
                                            self.last_planner_question = question
                                            logger.debug(f"📝 Built question from options: {question}")
                            else:
                                # For other long messages, show preview
                                preview = message.content[:200].replace('\n', ' ').strip()
                                logger.info(f"{preview}... ({len(message.content)} chars total)")
                                content_logged = True
                        else:
                            logger.info(message.content)
                            content_logged = True
                    
                    # Track context for user_proxy questions (internal use)
                    is_handoff = isinstance(message.content, str) and ("delegate" in message.content.lower() or "transfer" in message.content.lower())
                    is_error = isinstance(message.content, str) and "Error:" in message.content
                    is_user_message = source == "USER"
                    
                    # Store agent questions (not user messages, errors, or handoffs)
                    if not is_handoff and not is_error and not is_user_message:
                        if isinstance(message.content, str) and "?" in message.content and len(message.content) > 10:
                            self.last_planner_question = message.content
                        elif isinstance(message.content, list):
                            # Check list items for questions
                            for item in message.content:
                                if isinstance(item, dict) and 'content' in item:
                                    text = item['content']
                                    if isinstance(text, str) and "?" in text and len(text) > 10:
                                        self.last_planner_question = text
                    
                    # Track if this message is a final result (not a handoff or error)
                    if not is_handoff and not is_error:
                        last_readable_message = message
                        # Capture as potential final answer (last non-handoff TextMessage)
                        if message_type == "TextMessage" and hasattr(message, 'content'):
                            if isinstance(message.content, str):
                                final_answer = message.content
                            elif isinstance(message.content, list) and len(message.content) > 0:
                                # Handle list content (from multimodal or memory)
                                final_answer = str(message.content[0]) if not isinstance(message.content[0], dict) else str(message.content)
            
            except asyncio.TimeoutError:
                logger.error(f"⏱️ Task timed out after {timeout_seconds}s")
                if self.planner_result_callback:
                    await self.planner_result_callback("I'm sorry, that's taking too long. Please try again.")
                return
            
            # Use the final answer from streaming
            if final_answer is None:
                final_answer = "I couldn't complete that request."
            
            # Handle list content (from memory)
            if isinstance(final_answer, list):
                answer = str(final_answer)
            else:
                answer = final_answer
            
            # Clean up the answer for voice output - remove TERMINATE and other internal commands
            answer_clean = answer.replace("TERMINATE", "").strip()
            
            # Remove common internal phrases that slip through
            internal_phrases = [
                "Transferred to planner",
                "Transferred to web_searcher",
                "Transferred to synthesizer",
                "adopting the role of",
                "Quality approved",
                "The answer is ready for delivery",
            ]
            for phrase in internal_phrases:
                answer_clean = answer_clean.replace(phrase, "")
            
            # Filter out error messages from final answer
            if any(err in answer_clean for err in ["Error: Expecting value:", "JSONDecodeError", "line 1 column 1"]):
                logger.error(f"⚠️ Filtering out error message from final answer: {answer_clean}")
                answer_clean = "I encountered a technical issue. Let me try that again."
            
            # Clean up extra whitespace
            answer_clean = " ".join(answer_clean.split())
            
            logger.info(f"📤 Result: {answer_clean[:100]}..." if len(answer_clean) > 100 else f"📤 Result: {answer_clean}")
            
            # Add to conversation buffer (use cleaned version)
            self.conversation_buffer.append({"role": "assistant", "content": answer_clean})
            
            # Save memory if needed
            await self._save_memory_if_needed()
            
            # Call the result callback to speak the answer
            if self.planner_result_callback:
                await self.planner_result_callback(answer_clean)
            
            # Clean up completed task
            if task_id and task_id in self.active_tasks:
                logger.info(f"✅ Task '{task_name}' completed and removed from active tasks")
                del self.active_tasks[task_id]
            
        except Exception as e:
            logger.error(f"Error in planner team: {e}")
            if self.planner_result_callback:
                await self.planner_result_callback(f"I encountered an error processing your request: {str(e)}")
            
            # Clean up failed task
            if task_id and task_id in self.active_tasks:
                logger.info(f"❌ Task '{task_name}' failed and removed from active tasks")
                del self.active_tasks[task_id]
    
    async def process_user_input(
        self,
        user_input: str,
        speaker_id: str = None,
        speaker_name: str = None
    ) -> AsyncIterable[str]:
        """
        Main entry point - classify and route user input to appropriate agent.
        Supports multi-user with speaker tracking.
        """
        # Update current speaker if provided
        if speaker_id and speaker_name:
            self.set_current_user(speaker_id, speaker_name)
        
        # Use current speaker or fallback
        user_id = speaker_id or self.current_speaker_id or "casper_user"
        user_name = speaker_name or self.current_speaker_name or "User"
        
        # Filter out incomplete utterances and filler words
        user_input_stripped = user_input.strip()
        filler_words = ['uh', 'um', 'er', 'ah', 'the', 'and', 'to', 'a', 'of', 'in', 'on']
        
        # Skip if it's just a single filler word or very short incomplete phrase
        if len(user_input_stripped) < 4 or user_input_stripped.lower() in filler_words:
            logger.debug(f"⏭️ Skipping incomplete utterance: '{user_input_stripped}'")
            return  # Don't process single-word fillers
        
        # Also skip if it's just a single word followed by punctuation
        if len(user_input_stripped.split()) == 1 and user_input_stripped.rstrip('.!?').lower() in filler_words:
            logger.debug(f"⏭️ Skipping filler word: '{user_input_stripped}'")
            return
        
        # ✨ NEW: Check if this relates to an active task
        related_task_id = await self.check_active_task_relevance(user_input)
        
        if related_task_id:
            # User is continuing an active task - send directly to planner team
            task_info = self.active_tasks[related_task_id]
            logger.info(f"📨 Routing to active task '{task_info['name']}' instead of creating new conversation")
            
            # Queue the input for the active planner task
            # Note: This assumes planner team is waiting for user input via user_proxy
            if self.user_input_queue:
                await self.user_input_queue.put(user_input)
                logger.info(f"📬 Queued input for active task: {user_input}")
            return
        
        # Classify the query
        classification = await self.classify_query(user_input)
        
        # Route to appropriate handler
        if classification == "DIRECT":
            async for token in self.handle_direct_query(user_input, user_id, user_name):
                yield token
        else:  # PLANNER
            async for token in self.handle_planner_query(user_input):
                yield token
    
    async def _search_memories(
        self,
        query: str,
        limit: int = 3,
        user_id: str = "casper_user"
    ) -> List[str]:
        """Search memory for relevant context for specific user."""
        if not self.memory:
            return []
        
        try:
            logger.debug(f"🔍 Searching memories for user {user_id}: {query}...")
            
            # Use the Memory.from_config approach like in list_memories.py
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
            
            memory = Memory.from_config(config_dict=config)
            
            # Smart reranking: only for complex queries (6+ words)
            use_rerank = len(query.split()) > 5
            
            # Get more candidates if reranking (to give reranker better choices)
            candidate_limit = limit * 3 if use_rerank else limit
            
            # ✨ Search with user_id filter
            result = memory.search(
                query=query,
                user_id=user_id,  # Filter by speaker
                limit=candidate_limit,
                rerank=use_rerank
            )
            
            # Get top N after reranking
            all_results = result.get('results', [])
            top_results = all_results[:limit]
            
            logger.debug(f"📊 Memory search returned {len(top_results)} results (reranked: {use_rerank})")
            
            # Extract memory text from results
            memories = []
            if top_results:
                for mem in top_results:
                    if isinstance(mem, dict) and 'memory' in mem:
                        memories.append(mem['memory'])
                    elif isinstance(mem, str):
                        memories.append(mem)
            
            return memories
            
        except Exception as e:
            logger.error(f"Error searching memories: {e}", exc_info=True)
            return []
    
    async def _store_memory_for_user(
        self,
        user_input: str,
        agent_response: str,
        user_id: str = "casper_user",
        user_name: str = "User"
    ):
        """Store memory for specific user with graph relationships."""
        if not self.memory_service:
            return
        
        # ✨ Don't store memories for unknown speakers (those with default Speaker_XX names)
        if user_name.startswith("Speaker_"):
            logger.info(f"⏭️ Skipping memory storage for unknown speaker {user_id} - waiting for proper introduction")
            return
        
        # Build conversation message
        conversation = f"{user_name}: {user_input}\nCasper: {agent_response}"
        
        # ✨ For graph extraction, only pass user statements (not AI suggestions)
        # This prevents the graph from being polluted with hypothetical relationships
        # from the AI's responses instead of actual user facts
        messages = [
            {"role": "user", "content": user_input}
        ]
        
        # ✨ Detect graph relationships - only from user's actual statements
        enable_graph = self._should_enable_graph(user_input)  # Changed from conversation
        
        # ✨ Add speaker metadata (convert lists to strings for ChromaDB)
        metadata = {
            "speaker_id": user_id,
            "speaker_name": user_name,
            "timestamp": datetime.now().isoformat(),
            "conversation_participants": ",".join(list(self.all_users.keys())),  # Convert to comma-separated string
            "agent_response": agent_response  # Store agent response in metadata, not in graph extraction
        }
        
        # Queue memory write (non-blocking)
        self.memory_service.queue_memory_write(
            messages=messages,
            user_id=user_id,  # Store per speaker
            metadata=metadata,
            enable_graph=enable_graph
        )
    
    async def cleanup(self):
        """Cleanup resources when shutting down."""
        if self.memory_service:
            logger.info("Stopping memory service...")
            self.memory_service.stop()
        
        # Cleanup MCP workbench
        if self.web_search_workbench:
            logger.info("Stopping web search workbench...")
            try:
                await self.web_search_workbench.stop()
                logger.info("✅ Web search workbench stopped")
            except Exception as e:
                logger.error(f"❌ Error stopping workbench: {e}")
                logger.info("✅ Web search workbench stopped")
            except Exception as e:
                logger.error(f"❌ Error stopping workbench: {e}")
    
    async def start_background_processing(self):
        """Start background processing tasks (placeholder for compatibility)."""
        # Background processor is already started in __init__
        logger.info("✅ Background processing ready")
    
    def set_user_input_callback(self, callback):
        """Set callback function for user input requests."""
        self.user_input_callback = callback
        logger.info("✅ User input callback registered")
    
    def set_planner_result_callback(self, callback):
        """Set callback function for when planner completes in background."""
        self.planner_result_callback = callback
        logger.info("✅ Planner result callback registered")
    
    async def provide_user_response(self, response: str):
        """
        Provide user's response to a pending question.
        This is called from the voice pipeline when user speaks after being asked a question.
        
        Args:
            response: User's spoken response
        """
        logger.info(f"📥 User response received: {response}")
        await self.user_input_queue.put(response)
    
    async def _user_input_handler(self, prompt: str, cancellation_token: CancellationToken = None) -> str:
        """
        Handle user input requests from the planner team.
        This blocks execution until user responds via voice.
        
        Args:
            prompt: The question/request from the agent (often generic like "Handoff received")
            cancellation_token: Token for cancellation support
            
        Returns:
            User's response as a string
        """
        # Use the last planner message as context instead of generic prompt
        # This gives us the actual question (e.g., "Which showtime works for you?")
        actual_question = self.last_planner_question if self.last_planner_question else prompt
        
        logger.info(f"❓ Asking user: {actual_question[:100]}..." if len(actual_question) > 100 else f"❓ Asking user: {actual_question}")
        
        # If we have a callback registered (from voice pipeline), use it
        if self.user_input_callback:
            # Generate a unique question ID
            import time
            question_id = int(time.time() * 1000)
            
            # Store the ACTUAL question in pending queue (not the generic prompt)
            self.pending_user_questions[question_id] = actual_question
            
            # Call the callback to speak the ACTUAL question to the user
            try:
                await self.user_input_callback(actual_question, question_id)
            except Exception as e:
                logger.error(f"Error calling user input callback: {e}")
            
            # Wait for user response via the queue
            try:
                # Wait for user input with timeout
                response = await asyncio.wait_for(
                    self.user_input_queue.get(),
                    timeout=60.0  # 60 second timeout for user response
                )
                logger.info(f"✅ User answered")
                
                # Clean up pending question
                if question_id in self.pending_user_questions:
                    del self.pending_user_questions[question_id]
                
                return response
                
            except asyncio.TimeoutError:
                logger.error(f"⏱️ User input timeout for question {question_id}")
                # Clean up pending question
                if question_id in self.pending_user_questions:
                    del self.pending_user_questions[question_id]
                return "No response received. Please proceed with available information."
        
        else:
            # No callback registered - fallback behavior
            logger.warning("⚠️ No user input callback registered - cannot ask user")
            return f"Unable to get user input. Please proceed with available information or make a reasonable assumption."


# =============================================================================
# Singleton Instance Management
# =============================================================================

_agent_router_instance = None

def get_agent_router() -> AgentRouter:
    """Get or create the singleton AgentRouter instance."""
    global _agent_router_instance
    if _agent_router_instance is None:
        _agent_router_instance = AgentRouter()
    return _agent_router_instance
