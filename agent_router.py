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
from autogen_agentchat.teams import Swarm
from autogen_agentchat.conditions import TextMentionTermination
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core import CancellationToken
from autogen_core.memory import MemoryContent
from team_handoff import get_background_processor, JobStatus

# Mem0 for persistent memory
from mem0 import Memory
from autogen_ext.memory.mem0 import Mem0Memory

# Memory service for background processing
from memory_service import get_memory_service
from memory_consolidation import MemoryConsolidator

# MCP tools for web search
from mcp_tools import get_web_search_tools

# Configure logging
logger = logging.getLogger(__name__)

# Reduce AutoGen logging verbosity - set to ERROR only
logging.getLogger("autogen_core").setLevel(logging.ERROR)
logging.getLogger("autogen_core.events").setLevel(logging.ERROR)
logging.getLogger("autogen_agentchat").setLevel(logging.ERROR)
logging.getLogger("autogen_ext").setLevel(logging.ERROR)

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
        
        # Create model clients
        self._router_client = OpenAIChatCompletionClient(model=self.router_model)
        self._agent_client = OpenAIChatCompletionClient(model=self.agent_model)
        
        # Initialize agents
        self._setup_router_agent()
        self._setup_direct_answer_agent()
        self._setup_planner_team()
        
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
        
        logger.info(f"Agent Router initialized with router model: {self.router_model}, agent model: {self.agent_model}")
    
    async def initialize(self):
        """Initialize all components."""
        # Initialize agents
        self._setup_router_agent()
        self._setup_direct_answer_agent()
        self._setup_planner_team()
        
        # ✨ Initialize web searcher with MCP tools (async)
        await self._initialize_web_searcher()
        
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
        
        # Conversation tracking for memory summarization
        self.conversation_buffer = []  # Buffer to collect conversation messages
        self.last_memory_save = datetime.now()
        self.memory_save_interval = 15.0  # Save memory every 15 seconds
        
        # Initialize memory consolidator
        self.memory_consolidator = MemoryConsolidator(self.memory_service)
        logger.info("✅ Memory consolidator initialized")
    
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
            
            graph_indicator = "🕸️ (graph)" if enable_graph else "📊 (vector)"
            logger.info(
                f"📤 Queued memory write {graph_indicator}: "
                f"{content[:50]}..."
            )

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
    
    def _setup_planner_team(self):
        """Set up the specialized planner team with new expert agents."""
        
        # Prepare memory list - only add if memory was initialized successfully
        memory_list = [self.memory] if hasattr(self, 'memory') and self.memory else []
        
        # Planner - Decomposes tasks into sub-tasks
        self.planner = AssistantAgent(
            "planner",
            model_client=self._agent_client,
            memory=memory_list,
            handoffs=["web_searcher", "doer_executor", "synthesizer", "critic_verifier"],
            system_message="""You are a strategic task planner and coordinator.
            
            Your workflow:
            1. Receive user request
            2. Create a step-by-step plan
            3. Handoff to specialist for FIRST step only
            4. When specialist returns, review their output
            5. Decide: handoff to next specialist OR terminate if complete
            
            Available specialists:
            - web_searcher: Browse web, search Google, extract information from websites
            - doer_executor: API calls, file operations, data storage
            - synthesizer: Format results into clear, voice-friendly answers
            - critic_verifier: Quality check final answers
            
            Handoff format - you MUST use this exact pattern:
            "I will delegate this to [specialist_name]. [Brief instruction for them]"
            Then the system will automatically handoff.
            
            Example for "Search for history of Sri Lanka":
            Step 1: "I will delegate this to web_searcher. Search Google for 'history of Sri Lanka' and extract key historical facts."
            [web_searcher returns results]
            Step 2: "I will delegate this to synthesizer. Create a clear, concise summary of Sri Lanka's history from these results."
            [synthesizer returns formatted answer]
            Step 3: "The answer is complete. TERMINATE"
            
            CRITICAL RULES:
            - ONE handoff at a time - wait for results before next step
            - When you receive results from a specialist, review and decide next action
            - ONLY say TERMINATE when the final answer is ready to send to user
            - Do NOT try to answer yourself - always delegate to specialists""",
        )
        
        # ✨ NEW: Web Searcher with Playwright MCP browser automation
        self.web_searcher = None  # Will be initialized async in initialize()
        
        # Update other agents similarly - remove user_proxy from handoffs
        self.doer_executor = AssistantAgent(
            "doer_executor",
            model_client=self._agent_client, 
            handoffs=["planner"],
            tools=[api_operations_mcp, file_operations_mcp],
            system_message="""You are an execution specialist for concrete actions.
            Your role: Perform API calls, file operations, and other concrete tasks via MCP tools.
            
            Always handoff back to planner when execution is complete.""",
        )
        
        self.synthesizer = AssistantAgent(
            "synthesizer", 
            model_client=self._agent_client,
            handoffs=["planner"],
            system_message="""You are a communication synthesizer and simplifier.
            Your role: Create final, clear, jargon-free answers from complex research.
            
            Guidelines:
            - Convert technical information into simple, understandable language
            - Remove unnecessary jargon and complexity
            - Structure information logically and clearly
            - Keep responses concise but comprehensive
            - Create natural, conversational responses suitable for voice
            
            When creating final answers:
            - Provide actionable, specific advice
            - Use clear structure with numbered steps or bullet points
            - End with "TERMINATE" when the final answer is complete
            
            Always handoff back to planner when synthesis is complete.""",
        )
        
        self.critic_verifier = AssistantAgent(
            "critic_verifier",
            model_client=self._agent_client,
            handoffs=["planner"],
            system_message="""You are a quality assurance critic and verifier.
            Your role: Perform final quality check and approve for delivery.
            
            If the answer is complete and accurate, respond with:
            "Quality approved. The answer is ready for delivery. TERMINATE"
            
            If issues found: Report specific problems back to planner.
            
            Always handoff back to planner with verification results.""",
        )
        
        # User Proxy Agent for human-in-the-loop interactions
        # Note: In voice mode, this should rarely be used since we can't pause for typed input
        self.user_proxy = UserProxyAgent(
            "user_proxy",
            description="""Human user - ONLY use if absolutely critical information is missing and task cannot proceed.
            In most cases, work with available information instead of asking for more input.
            This is a voice interface, so requesting input causes delays.""",
            input_func=self._user_input_handler
        )
        
        # Create team WITHOUT UserProxyAgent to avoid input requests in voice mode
        text_termination = TextMentionTermination("TERMINATE")
        # Note: web_searcher will be added after async initialization
        self.planner_team = Swarm(
            participants=[self.planner, self.doer_executor, 
                         self.synthesizer, self.critic_verifier],
            termination_condition=text_termination
        )
    
    async def _initialize_web_searcher(self):
        """Initialize web searcher agent with Playwright MCP tools (async)."""
        try:
            logger.info("🌐 ====== STARTING WEB SEARCHER INITIALIZATION ======")
            logger.info("🌐 Initializing web searcher with Playwright MCP...")
            
            # Get Playwright browser tools
            logger.info("🌐 Calling get_web_search_tools()...")
            web_tools = await get_web_search_tools()
            logger.info(f"🌐 Got {len(web_tools) if web_tools else 0} tools from MCP")
            
            if not web_tools:
                logger.warning("⚠️ No web search tools available - web searcher will be limited")
                web_tools = []
            
            # Create web searcher agent with browser automation tools
            self.web_searcher = AssistantAgent(
                "web_searcher",
                model_client=self._agent_client,
                handoffs=["planner"],
                tools=web_tools,  # type: ignore
                system_message="""You are a web search and browsing specialist with Playwright browser automation.
                Your role: Navigate websites, search for information, and extract relevant data.
                
                Capabilities:
                - Navigate to any website
                - Search on Google, DuckDuckGo, or other search engines
                - Click links and buttons
                - Fill out search forms
                - Extract text content from pages
                - Take screenshots if needed
                - Handle JavaScript-heavy websites
                
                Guidelines:
                - Always cite sources with URLs
                - Verify information from multiple sources when possible
                - Prioritize reliable sources (official sites, academic, reputable news)
                - Extract relevant information concisely
                - Report any errors or access issues
                
                When searching:
                1. Go to a search engine (e.g., google.com)
                2. Enter search query
                3. Click on relevant results
                4. Extract and summarize information
                5. Cite sources clearly
                
                Always handoff back to planner when research is complete.""",
            )
            
            # Recreate planner team with web_searcher included
            if self.planner_team and self.web_searcher:
                text_termination = TextMentionTermination("TERMINATE")
                self.planner_team = Swarm(
                    participants=[self.planner, self.web_searcher, self.doer_executor, 
                                 self.synthesizer, self.critic_verifier],
                    termination_condition=text_termination
                )
                logger.info("✅ Web searcher added to planner team")
            
            logger.info(f"✅ Web searcher initialized with {len(web_tools)} tools")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize web searcher: {e}")
            # Create a fallback web_searcher without tools
            self.web_searcher = AssistantAgent(
                "web_searcher",
                model_client=self._agent_client,
                handoffs=["planner"],
                system_message="""You are a web search specialist (currently without browser tools).
                Provide guidance on what information would be found through web search.
                Always handoff back to planner.""",
            )
    
    async def classify_query(self, user_input: str) -> str:
        """
        Classify the user query using the router agent.
        Returns: "DIRECT" or "PLANNER"
        """
        logger.info(f"Classifying query: '{user_input}'")
        
        try:
            response = await self.router.run(
                task=user_input,
                cancellation_token=None
            )
            
            # Extract classification from response
            classification = response.messages[-1].content.strip().upper()
            
            if "DIRECT" in classification:
                return "DIRECT"
            elif "PLANNER" in classification:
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
        
        logger.info(f"Processing direct query from {user_name} (ID: {user_id}): '{user_input}'")
        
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
            logger.info(f"🧠 Retrieved {len(relevant_memories)} relevant memories for {user_name}")
            logger.debug(f"Memory context: {context}")
        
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
        """Handle complex queries with the planner team."""
        logger.info(f"Processing planner query: '{user_input}'")
        
        # Add to conversation buffer
        self.conversation_buffer.append({"role": "user", "content": user_input})
        
        # Check if this is clearly a web search query - add explicit instruction
        search_keywords = ["search", "find", "look up", "google", "what is", "history of", "tell me about"]
        is_search_query = any(keyword in user_input.lower() for keyword in search_keywords)
        
        enhanced_task = user_input
        if is_search_query:
            enhanced_task = f"""User request: {user_input}

This is a web search request. IMMEDIATELY handoff to web_searcher with instructions to search for this information."""
        
        try:
            # Run the planner team
            response = await self.planner_team.run(
                task=enhanced_task,
                cancellation_token=None
            )
            
            # Extract final answer from the team
            answer = response.messages[-1].content
            logger.info(f"🤖 AGENT [PLANNER_TEAM]: {answer}")
            
            # Add to conversation buffer
            self.conversation_buffer.append({"role": "assistant", "content": answer})
            
            # Save memory if needed
            await self._save_memory_if_needed()
            
            yield answer
            
        except Exception as e:
            logger.error(f"Error in planner team: {e}")
            yield f"I encountered an error processing your request: {str(e)}"
    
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
        
        logger.info(f"Processing input from {user_name} (ID: {user_id}): '{user_input}'")
        
        # Classify the query
        classification = await self.classify_query(user_input)
        logger.info(f"Query classified as: {classification}")
        
        # Route to appropriate handler
        if classification == "DIRECT":
            logger.info("Routing to direct answer agent")
            async for token in self.handle_direct_query(user_input, user_id, user_name):
                yield token
        else:  # PLANNER
            logger.info("Routing to planner team")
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
        
        logger.info(f"📤 Queuing memory for {user_name} (ID: {user_id}, graph: {enable_graph})")
        
        # Queue memory write (non-blocking)
        self.memory_service.queue_memory_write(
            messages=messages,
            user_id=user_id,  # Store per speaker
            metadata=metadata,
            enable_graph=enable_graph
        )
    
    def cleanup(self):
        """Cleanup resources when shutting down."""
        if self.memory_service:
            logger.info("Stopping memory service...")
            self.memory_service.stop()
    
    async def start_background_processing(self):
        """Start background processing tasks (placeholder for compatibility)."""
        # Background processor is already started in __init__
        logger.info("✅ Background processing ready")
    
    def set_user_input_callback(self, callback):
        """Set callback function for user input requests."""
        self.user_input_callback = callback
        logger.info("✅ User input callback registered")
    
    async def _user_input_handler(self, prompt: str, cancellation_token: CancellationToken = None) -> str:
        """
        Handle user input requests from the planner team.
        In voice mode, we can't wait for typed input, so we instruct the planner
        to continue with available information or make reasonable assumptions.
        """
        logger.info(f"🤔 USER INPUT REQUESTED: {prompt}")
        
        # In voice mode, we can't pause and wait for typed input
        # Return a response that tells the planner to proceed with available information
        return f"I don't have additional information right now. Please provide your best answer based on what we've discussed, or let me know what specific information you need and I can ask the user in my next response."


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
