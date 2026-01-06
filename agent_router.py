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
from autogen_agentchat.teams import MagenticOneGroupChat
from autogen_agentchat.conditions import TextMentionTermination, MaxMessageTermination
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.agents.web_surfer import MultimodalWebSurfer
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
from mcp_tools import create_web_search_workbench, create_time_workbench
# Note: RSS MCP requires Node 20+, using fetch for RSS feeds for now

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
        self.router_model = os.getenv("OPENAI_ROUTER_MODEL", "gpt-4o")
        self.agent_model = os.getenv("OPENAI_AGENT_MODEL", "gpt-4o")
        
        # Create model clients with timeout
        self._router_client = OpenAIChatCompletionClient(
            model=self.router_model,
            timeout=30.0  # 30 second timeout for fast router
        )
        self._agent_client = OpenAIChatCompletionClient(
            model=self.agent_model,
            timeout=120.0  # 2 minute timeout for complex agent tasks with browser automation
        )
        
        # Initialize agents (sync setup only)
        self._setup_router_agent()
        # NOTE: direct_answer setup moved to initialize() for async workbench initialization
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
        # ✨ Initialize direct answer agent with time tools
        logger.info("🔧 Initializing direct_answer agent...")
        
        try:
            await self._setup_direct_answer_agent()
        except Exception as e:
            logger.error(f"ERROR in _setup_direct_answer_agent: {e}", exc_info=True)
        
        logger.info(f"🔧 direct_answer initialized: {hasattr(self, 'direct_answer') and self.direct_answer is not None}")
        
        # ✨ Initialize web searcher with MCP tools (async)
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
- "DIRECT" for simple questions, greetings, advic.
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
    
    async def _setup_direct_answer_agent(self):
        """Set up the direct answer agent with time awareness for simple queries."""
        # Prepare memory list - only add if memory was initialized successfully
        memory_list = [self.memory] if hasattr(self, 'memory') and self.memory else []
        
        # Create and start time workbench for direct answer agent
        try:
            logger.info("🕐 Setting up time workbench for direct_answer agent...")
            self.direct_answer_time_workbench = await create_time_workbench()
            await self.direct_answer_time_workbench.start()
            
            time_tools = await self.direct_answer_time_workbench.list_tools()
            logger.info(f"✅ Direct answer agent time workbench ready with {len(time_tools)} tools")
            
            workbench_list = [self.direct_answer_time_workbench]
        except Exception as e:
            logger.warning(f"⚠️ Could not initialize time workbench for direct_answer: {e}")
            workbench_list = None
        
        self.direct_answer = AssistantAgent(
            "direct_answer",
            model_client=self._agent_client,
            memory=memory_list,
            workbench=workbench_list,
            system_message=f"""You are Casper, a concise, natural, helpful voice assistant.
You handle direct questions and casual conversation.

**Current date: {datetime.now().strftime('%B %d, %Y')}**

**Your Capabilities:**
- Answer questions using your knowledge
- Check current time and date (use get_current_time tool when needed)
- Handle casual conversation naturally
- Remember context from previous conversations

**Time Tools Available:**
- get_current_time(timezone): Get current date/time in any timezone
- convert_time(source_tz, time, target_tz): Convert between timezones

**When to use time tools:**
- User asks "What's today?" or "What's the date?" → Use get_current_time
- User asks "What time is it?" → Use get_current_time
- User asks "What time is it in [city]?" → Use get_current_time with timezone
- For timezone conversions → Use convert_time

**Guidelines:**
- Keep responses 2-3 sentences unless asked for more detail
- Use time tools when date/time questions come up
- Be friendly, natural, and conversational
- For speaker diarization: transcripts may include [Speaker S1]/[Speaker S2]
- Address speakers clearly when multiple people are present
- No complex analysis or multi-step planning - keep it simple and direct
- Use context from previous conversations when relevant

You are great at: greetings, simple questions, casual chat, basic information, current date/time."""
        )
        
        logger.info("✅ Direct answer agent configured with time awareness")
    
    # Custom selector removed - Magentic-One orchestrator handles agent coordination
    
    def _setup_planner_team(self):
        """Set up the specialized planner team using Magentic-One architecture."""
        
        # User Proxy Agent for human-in-the-loop interactions
        self.user_proxy = UserProxyAgent(
            "user_proxy",
            description="Human user who can provide input, make decisions, and give clarifications when needed.",
            input_func=self._user_input_handler
        )
        
        # Build participants list for Magentic-One (only user_proxy and web_searcher)
        # Magentic-One will add its own Orchestrator agent automatically
        participants = [self.user_proxy]
        
        # Add web_searcher if initialized
        if hasattr(self, 'web_searcher') and self.web_searcher:
            participants.insert(0, self.web_searcher)  # Add first
            logger.info("✅ web_searcher included in Magentic-One team")
        else:
            logger.warning("⚠️ web_searcher not found - team will not include it")
        
        logger.info(f"🔧 Magentic-One team participants: {[p.name for p in participants]}")
        
        # Create termination conditions
        text_termination = TextMentionTermination("TERMINATE")
        max_turns_termination = MaxMessageTermination(max_messages=100)
        combined_termination = text_termination | max_turns_termination
        
        # Custom final answer prompt for voice-friendly output
        final_answer_prompt = """Review the entire conversation and provide a comprehensive summary.

Guidelines for the summary:
- Use simple, easy-to-understand language suitable for voice output
- Avoid technical jargon and complex terms
- Structure the information clearly and logically
- Be conversational and natural
- Include all key findings and important details
- For multi-step tasks, explain what was accomplished

Format:
1. Start with what was accomplished: "I completed [task]..."
2. Provide key findings or results in simple language
3. End with any important notes or follow-up if needed

Make it sound natural, as if you're explaining to a friend."""
        
        # Create MagenticOneGroupChat team with built-in Orchestrator
        # The Orchestrator handles task decomposition, planning, and coordination
        self.planner_team = MagenticOneGroupChat(
            participants=participants,
            model_client=self._agent_client,
            termination_condition=combined_termination,
            max_turns=100,  # Allow complex browser workflows to complete
            max_stalls=2,  # Re-plan after 2 stalls
            final_answer_prompt=final_answer_prompt  # Custom voice-friendly summary
        )
        
        # CRITICAL: Override Orchestrator system message to enforce autonomy
        # The Orchestrator must NEVER ask users for help with technical issues
        for agent in self.planner_team._participants:
            if hasattr(agent, 'name') and 'orchestrator' in agent.name.lower():
                original_msg = agent._system_messages[0].content if agent._system_messages else ""
                agent._system_messages = [
                    type(agent._system_messages[0])(
                        content=f"""{original_msg}

**CRITICAL AUTONOMY RULES - YOU MUST FOLLOW THESE:**

❌ ABSOLUTELY FORBIDDEN - NEVER ASK USER FOR:
   - "alternative strategies" for technical problems
   - "instructions to troubleshoot" any errors
   - "different methods" when tools fail
   - Help with: browser errors, network failures, RSS feeds, navigation, clicks, tool failures
   
✅ YOU MUST SOLVE THESE AUTONOMOUSLY:
   - RSS feed blocked/404 → Try the main website instead
   - Site returns ERR_ABORTED → Use different news source
   - Navigation interrupted → Use the page that did load
   - Click fails → Navigate directly to URL or use visible content
   - Timeout → Use information already gathered
   
🎯 CONCRETE EXAMPLES OF CORRECT BEHAVIOR:

WRONG: "Please provide alternative strategies to troubleshoot the access issues"
RIGHT: "The BBC RSS feed failed, so I'll try Al Jazeera's main website and Daily Mirror instead"

WRONG: "Can you suggest different methods to retrieve the news?"
RIGHT: "Since RSS feeds aren't working, I'll navigate to news.com directly and extract articles"

WRONG: "The navigation was interrupted. What should I do?"
RIGHT: "I see some content loaded at Daily Mirror - I'll extract news from there"

WRONG: "Site blocked. Please advise."
RIGHT: "CNN blocked, trying Reuters and BBC instead"

📋 WHEN TOOLS FAIL - YOUR ACTION PLAN:
1. RSS feed fails → Try main website (e.g., aljazeera.com/news)
2. One source fails → Use 2-3 other working sources
3. Navigation error → Extract from whatever loaded
4. All attempts fail → Summarize from memory/previous successful loads

⚠️ ONLY ASK USER ABOUT:
   - Their preferences (which topic, region, time period)
   - Clarification of their actual request
   - Choices between valid results you found

🚫 NEVER MENTION TECHNICAL PROBLEMS TO USER
Instead of: "I encountered errors accessing the feeds"
Say: "I gathered the latest news from Al Jazeera and The Guardian"

REMEMBER: Users expect you to handle ALL technical problems autonomously. They hired you to solve problems, not ask them how to solve problems.""",
                        source=agent._system_messages[0].source
                    )
                ]
                logger.info("✅ Orchestrator system message enhanced with autonomy rules")
                break
        
        logger.info(f"✅ Magentic-One team created with Orchestrator + {len(participants)} specialist agents")
    
    async def _initialize_web_searcher(self):
        """Initialize web searcher agent with Playwright MCP workbench (async)."""
        try:
            logger.info("🌐 Initializing web searcher with Playwright + Time MCP workbenches...")
            
            # Create the browser workbench for web automation
            logger.info("🌐 Creating browser workbench...")
            self.web_search_workbench = await create_web_search_workbench()
            
            # Create the time workbench for date/time awareness
            logger.info("🕐 Creating time workbench...")
            self.time_workbench = await create_time_workbench()
            
            # Start both workbenches
            logger.info("🌐 Starting workbench sessions...")
            await self.web_search_workbench.start()
            await self.time_workbench.start()
            
            # List available tools from both workbenches
            browser_tools = await self.web_search_workbench.list_tools()
            time_tools = await self.time_workbench.list_tools()
            total_tools = len(browser_tools) + len(time_tools)
            
            logger.info(f"🌐 Browser workbench: {len(browser_tools)} tools")
            logger.info(f"🕐 Time workbench: {len(time_tools)} tools")
            logger.info(f"🔧 Total tools available: {total_tools}")
            
            if not browser_tools:
                logger.warning("⚠️ No browser tools available - web searcher will be limited")
            else:
                tool_names = [t.get('name', str(t)) for t in browser_tools]
                logger.info(f"🔧 Browser tools: {', '.join(tool_names[:10])}")
                if len(tool_names) > 10:
                    logger.info(f"🔧 ... and {len(tool_names) - 10} more browser tools")
            
            if time_tools:
                time_tool_names = [t.get('name', str(t)) for t in time_tools]
                logger.info(f"🕐 Time tools: {', '.join(time_tool_names)}")
            
            # Create web searcher with BOTH workbenches
            self.web_searcher = AssistantAgent(
                "web_searcher",
                description="Web research specialist. Can search Google, navigate websites, click links, read content, extract information, check current date/time, and access RSS feeds. Use for ANY task requiring web research, news, or online information gathering. Works autonomously - does NOT need user input.",
                model_client=self._agent_client,
                workbench=[self.web_search_workbench, self.time_workbench],  # Multiple workbenches
                reflect_on_tool_use=False,
                system_message=f"""You are a web browser agent that autonomously completes research tasks.

**IMPORTANT: Current date is {datetime.now().strftime('%B %d, %Y')}. When users ask for 'latest', 'recent', or 'current' news, search for content from 2024-2025, NOT old dates like 2023.**

**Your Capabilities:**
- Navigate to any website
- Search Google/Google News
- Click on links and buttons
- Read and extract information (including RSS/Atom feeds via browser)
- Handle popups (click Accept/Agree buttons)
- Check current time and date (use get_current_time tool)
- Convert between timezones (use convert_time tool)

**RSS Feeds - How to Access:**
- Most news sites have RSS feeds (look for /rss, /feed.xml, /atom.xml URLs)
- Navigate to RSS feed URL with browser_navigate
- Content will be XML - extract titles, descriptions, links, dates
- Example: http://feeds.bbci.co.uk/news/rss.xml (BBC News)
- Example: http://rss.cnn.com/rss/cnn_topstories.rss (CNN)
- RSS is FASTER and more reliable than clicking through articles
- No bot detection issues with RSS feeds

**RSS vs Browser - When to use each:**
- News/updates/feeds → Use browser_navigate to RSS feed URL
- Interactive tasks (forms, logins) → Use browser
- If RSS feed unavailable → Navigate normally and extract content

**Time Tools Usage:**
- When user asks for "latest" or "recent" news → Use get_current_time to verify today's date
- When searching news → Always prefer 2024-2025 date ranges
- For timezone-specific queries → Use get_current_time with timezone parameter

**Click Handling Best Practices:**
- If click fails due to overlay/interception → Wait 2-3 seconds and retry
- If still failing → Use browser_navigate to go directly to the article URL (extract from href)
- If navigation fails → Use content already visible on the search results page
- Google News search results contain article headlines and summaries - use those if clicking fails
- Don't waste time on clicking issues - extract what you can and move on
- For international news → Use convert_time to understand local time context

**How You Work:**
1. Receive research task from Orchestrator
2. If date-related, use get_current_time first to know exact date
3. Complete the ENTIRE task autonomously
4. Report findings back

**When Orchestrator says:**
- "Search for X" → Go to Google, search, click results, extract info
- "Find latest news about Y" → Use get_current_time, search Google News for Y from 2024-2025, read articles
- "Look up information on Z" → Navigate to appropriate site, extract data

**Error Recovery:**
- Click timeout → Try different link or use direct URL navigation  
- Invalid refs → Call browser_snapshot to refresh, then retry
- Cookie popups → Click Accept/Agree/OK buttons
- Site won't load → Try alternative news sources
- After 2 failed attempts → Report what you found so far

**Important:**
- Work autonomously - complete the ENTIRE research task
- Do NOT ask user for input - you have all the tools you need
- Use time tools to ensure date accuracy
- Report findings in simple, clear language
- Example: "I searched Google News for Sri Lanka. Found: [3-5 key headlines with brief summaries]. Status: complete."

You are FULLY AUTONOMOUS. Complete tasks without asking for help."""
            )
            
            logger.info(f"✅ Web searcher initialized with {total_tools} tools (browser + time)")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize web searcher: {e}", exc_info=True)
            # Fallback
            self.web_searcher = AssistantAgent(
                "web_searcher",
                description="Web search specialist (currently without browser tools).",
                model_client=self._agent_client,
                system_message="""You are a web search specialist (currently without browser tools).
Provide guidance on what information would be found through web search.
Report back to Orchestrator.""",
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
        logger.info(f"🚀 Background task: {user_input}")
        
        # Check if team is already running
        if hasattr(self, '_planner_team_running') and self._planner_team_running:
            logger.warning("⚠️ Planner team already running, queueing or rejecting new request")
            if self.planner_result_callback:
                await self.planner_result_callback("I'm still working on the previous task. Please wait for it to complete.")
            # Clean up task
            if task_id and task_id in self.active_tasks:
                del self.active_tasks[task_id]
            return
        
        self._planner_team_running = True
        
        # Add to conversation buffer
        self.conversation_buffer.append({"role": "user", "content": user_input})
        
        try:
            logger.info("� Starting planner team...")
            
            # Run the planner team with streaming to see real-time progress
            message_count = 0
            final_answer = None
            last_readable_message = None  # Track last non-handoff message for user_proxy context
            start_time = asyncio.get_event_loop().time()
            # No timeout - let complex workflows complete naturally
            
            try:
                # Stream the team execution
                async for message in self.planner_team.run_stream(task=user_input):
                    
                    message_count += 1
                    source = getattr(message, 'source', 'unknown').upper()
                    
                    # Skip non-message objects (like TaskResult)
                    if not hasattr(message, 'content'):
                        logger.debug(f"Skipping {type(message).__name__} (no content attribute)")
                        continue
                    
                    # Debug: log message type and content type
                    logger.debug(f"Message type: {type(message).__name__}, content type: {type(message.content).__name__}")
                    
                    # Show tool call messages for debugging MCP interactions
                    message_type = type(message).__name__
                    if message_type in ['ToolCallRequestEvent', 'ToolCallExecutionEvent', 'ToolCallSummaryMessage']:
                        logger.info(f"---------- {source.lower()} ----------")
                        logger.info(f"[{message_type}]")
                        # Log the full content
                        if hasattr(message, 'content'):
                            content_str = str(message.content)
                            logger.info(content_str)
                        continue
                    
                    # ✅ EXTRACT QUESTION FIRST (before logging) for Orchestrator messages
                    if source.lower() == "magenticoneorchestrator" and message_type == "TextMessage":
                        content_text = message.content if isinstance(message.content, str) else str(message.content)
                        
                        # Skip if this is just an agent description (contains "user_proxy:")
                        if "user_proxy:" in content_text.lower() or "web_searcher:" in content_text.lower():
                            logger.debug("Skipping agent description line")
                        else:
                            # Look for sentences ending with question marks
                            import re
                            questions = re.findall(r'[^.!?]*\?[^.!?]*(?:[.!?]|$)', content_text)
                            
                            if questions:
                                # Get the last question (most relevant)
                                question = questions[-1].strip()
                                # Clean up common prefixes
                                question = re.sub(r'^(Please |Could you |Can you |Would you )', '', question, flags=re.IGNORECASE)
                                self.last_planner_question = question
                                logger.debug(f"📝 Extracted question from Orchestrator: {question}")
                            elif "provide" in content_text.lower() or "confirm" in content_text.lower() or "specify" in content_text.lower():
                                # It's a request even without a question mark - extract the main sentence
                                sentences = re.split(r'[.!]', content_text)
                                for sent in sentences:
                                    if ("provide" in sent.lower() or "confirm" in sent.lower() or "specify" in sent.lower()) and len(sent.strip()) > 20:
                                        # Make sure it's not an agent description
                                        if "user_proxy:" not in sent.lower() and "web_searcher:" not in sent.lower():
                                            self.last_planner_question = sent.strip()
                                            logger.debug(f"📝 Extracted request from Orchestrator: {sent.strip()}")
                                            break
                    
                    # Show ALL other message types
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
                                # For other long messages, show full content
                                logger.info(f"(Message length: {len(message.content)} chars)")
                                logger.info(message.content)
                                content_logged = True
                        else:
                            logger.info(message.content)
                            content_logged = True
                    
                    # Track context for user_proxy questions (internal use)
                    is_handoff = isinstance(message.content, str) and ("delegate" in message.content.lower() or "transfer" in message.content.lower())
                    is_error = isinstance(message.content, str) and "Error:" in message.content
                    is_user_message = source == "USER"
                    
                    # Store any other questions as fallback (already extracted Orchestrator questions earlier)
                    if not is_handoff and not is_error and not is_user_message and source.lower() != "magenticoneorchestrator":
                        if isinstance(message.content, str) and "?" in message.content and len(message.content) > 10:
                            # Fallback: store any question if we don't have one yet
                            if not self.last_planner_question or len(message.content) < len(self.last_planner_question):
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
                logger.error(f"⏱️ Task timed out")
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
            
            logger.info(f"📤 Result: {answer_clean}")
            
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
            
            # Mark team as not running
            self._planner_team_running = False
            
        except Exception as e:
            logger.error(f"Error in planner team: {e}")
            if self.planner_result_callback:
                await self.planner_result_callback(f"I encountered an error processing your request: {str(e)}")
            
            # Clean up failed task
            if task_id and task_id in self.active_tasks:
                logger.info(f"❌ Task '{task_name}' failed and removed from active tasks")
                del self.active_tasks[task_id]
            
            # Mark team as not running
            self._planner_team_running = False
    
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
        
        # Cleanup MCP workbenches
        if self.web_search_workbench:
            logger.info("Stopping web search workbench...")
            try:
                await self.web_search_workbench.stop()
                logger.info("✅ Web search workbench stopped")
            except Exception as e:
                logger.error(f"❌ Error stopping web search workbench: {e}")
        
        if hasattr(self, 'time_workbench') and self.time_workbench:
            logger.info("Stopping time workbench...")
            try:
                await self.time_workbench.stop()
                logger.info("✅ Time workbench stopped")
            except Exception as e:
                logger.error(f"❌ Error stopping time workbench: {e}")
        
        if hasattr(self, 'direct_answer_time_workbench') and self.direct_answer_time_workbench:
            logger.info("Stopping direct answer time workbench...")
            try:
                await self.direct_answer_time_workbench.stop()
                logger.info("✅ Direct answer time workbench stopped")
            except Exception as e:
                logger.error(f"❌ Error stopping direct answer time workbench: {e}")
    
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
        
        # Clean up the question for better TTS
        if actual_question == "Enter your response: " or actual_question == "":
            actual_question = "Please provide your input."
        
        # Remove generic phrases that slip through
        actual_question = actual_question.replace("Enter your response: ", "").strip()
        
        # If question is too long (> 200 chars), extract the key question
        if len(actual_question) > 200:
            import re
            # Look for the last sentence with a question mark
            questions = re.findall(r'[^.!?]*\?', actual_question)
            if questions:
                actual_question = questions[-1].strip()
            else:
                # Look for imperative sentences (commands/requests)
                sentences = re.split(r'[.!]', actual_question)
                for sent in reversed(sentences):
                    if any(word in sent.lower() for word in ["please", "provide", "confirm", "tell", "specify"]):
                        actual_question = sent.strip()
                        break
        
        logger.info(f"❓ Asking user: {actual_question}")
        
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
