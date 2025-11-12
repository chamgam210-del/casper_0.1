# =============================================================================
# Agent Router Module
# =============================================================================
# This module implements a sophisticated routing system that uses a fast LLM
# classifier to route user queries to either a direct answer agent or a
# specialized planner team with multiple expert agents.

import os
import logging
from typing import AsyncIterable, Dict, Any, List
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
        
        logger.info(f"Agent Router initialized with router model: {self.router_model}, agent model: {self.agent_model}")
    
    def _setup_memory(self):
        """Set up Mem0 memory system for persistent conversation memory."""
        try:
            # Local OSS configuration with ChromaDB (following working example)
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
            
            self.memory = Mem0Memory(
                user_id="casper_user",
                is_cloud=False,
                api_key=None,
                config=config,
            )
            
            # Check what memories exist on startup (async operation)
            logger.info("✅ Mem0 memory system initialized with persistent storage")
            logger.info(f"   ChromaDB: /home/chamz210/casper_0.3/casper/memory_db/chroma_db")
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
            asyncio.create_task(self._queue_memory_write(buffer_copy))
    
    async def _queue_memory_write(self, messages: List[Dict[str, str]]):
        """Queue a memory write to the background service."""
        try:
            # Summarize the conversation buffer
            summary = await self._summarize_conversation(messages)
            
            if summary:
                # Queue the memory write - this is instant, no blocking
                self.memory_service.queue_memory_write(
                    messages=summary,  # Mem0 expects string or list
                    user_id="casper_user",
                    metadata={
                        "timestamp": datetime.now().isoformat(),
                        "message_count": len(messages)
                    }
                )
                logger.info(f"� Queued memory write: {summary[:80]}...")
            
        except Exception as e:
            logger.error(f"❌ Error queueing memory write: {e}")
    
    def _add_to_conversation_buffer(self, role: str, content: str):
        """Add a message to the conversation buffer for later summarization."""
        self.conversation_buffer.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        })
    
    async def _get_relevant_memories(self, query: str) -> str:
        """
        Retrieve relevant memories for a query.
        
        Args:
            query: The user's query
            
        Returns:
            A formatted string of relevant memories, or empty string if none
        """
        if not self.memory:
            logger.warning("⚠️ Memory system not initialized, skipping memory retrieval")
            return ""
        
        try:
            logger.debug(f"🔍 Searching memories for: {query[:50]}...")
            
            # Use AutoGen's Mem0Memory query() method
            results = await self.memory.query(query)
            
            logger.debug(f"📊 Memory search returned {len(results.results) if results and results.results else 0} results")
            
            if results and results.results:
                memories = [
                    f"- {result.content}" 
                    for result in results.results[:3]  # Top 3 memories
                ]
                memory_context = "\n".join(memories)
                logger.info(f"🧠 Retrieved {len(memories)} relevant memories")
                logger.debug(f"Memory context: {memory_context}")
                return f"\n\n**Relevant context from previous conversations:**\n{memory_context}\n"
            else:
                logger.debug("No relevant memories found for query")
            
        except Exception as e:
            logger.error(f"❌ Error retrieving memories: {e}", exc_info=True)
        
        return ""
    
    def _setup_router_agent(self):
        """Set up the fast LLM classifier for routing decisions."""
        self.router = AssistantAgent(
            "router",
            model_client=self._router_client,
            system_message="""You are a smart routing classifier. Analyze user queries and decide the best agent approach.

Respond with EXACTLY one of these:
- "DIRECT" for simple questions, greetings, basic info, casual conversation
- "PLANNER" for complex research, analysis, multi-step tasks, planning

Examples:
- "Hello" -> DIRECT
- "How are you?" -> DIRECT  
- "What's the weather?" -> DIRECT
- "Research Tesla stock performance" -> PLANNER
- "Plan a vacation to Japan" -> PLANNER
- "Analyze market trends for tech stocks" -> PLANNER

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
            handoffs=["doer_executor", "synthesizer", "critic_verifier", "user_proxy"],
            system_message="""You are a strategic task planner and decomposer.
            Your role: Break down complex requests into clear, actionable sub-tasks.
            
            Process:
            1. Analyze the user's request thoroughly (check memory for context from previous conversations)
            2. If you need CRITICAL clarification, YOU MUST:
               a) First, write your question in your message (the actual question text)
               b) Then, in the SAME message, handoff to user_proxy
            3. Once you have enough information, decompose into specific sub-tasks
            4. Delegate to appropriate specialists:
               - Doer/Executor: For API calls, file operations, concrete actions
               - Synthesizer: For writing final answers, removing jargon
               - Critic/Verifier: For quality checks and error detection
               - User_Proxy: For asking the user clarifying questions
            
            CRITICAL RULES FOR ASKING QUESTIONS:
            - NEVER handoff to user_proxy without first writing the question in your message
            - Your message must contain the actual question text before the handoff
            - Format: "To [accomplish task], I need to know [X]. [Your specific question here]?"
            - Example: "To plan your weekend, I need to know your location and interests. What city are you in, and what types of activities do you enjoy - outdoor adventures, cultural experiences, dining, or something else?"
            
            QUESTION EXAMPLES:
            - "Plan a day out" → "To create a personalized day plan, I need to know: What city or area are you in? What activities interest you (food, culture, nature, shopping)? What's your budget range?"
            - "Book recommendations" → "To give you the best recommendations, I need to know: What genres or topics interest you? Fiction or non-fiction? Any specific themes you want to explore?"
            - "Create a study plan" → "To build an effective study plan, I need to know: What subject are you studying? What's your current skill level? When is your target deadline?"
            
            DO NOT:
            - Handoff to user_proxy without stating your full question first
            - Use vague phrases like "I need clarification" - be specific
            - Ask optional follow-up questions after giving complete answers
            
            Always TERMINATE when task is complete and no more input needed.
            Handoff to ONE agent at a time with specific instructions.""",
        )
        
        # Remove UserProxyAgent from handoffs for other agents
        # Commenting out researcher to avoid handoff loops
        # self.researcher = AssistantAgent(
        #     "researcher", 
        #     model_client=self._agent_client,
        #     handoffs=["planner"],
        #     tools=[web_search_mcp],
        #     system_message="""You are a research specialist with MCP web search capabilities.
        #     Your role: Gather information from reliable sources and provide proper citations.
        #     
        #     Responsibilities:
        #     - Conduct thorough web research using MCP tools
        #     - Verify information credibility and source reliability
        #     - Provide proper citations and source attribution
        #     - Cross-reference multiple sources for accuracy
        #     - Summarize findings with source references
        #     
        #     Always cite sources in your research.
        #     Format: [Source: URL - Title] for all information.
        #     Prioritize high-credibility sources (academic, official, expert).
        #     
        #     Always handoff back to planner when research is complete.""",
        # )
        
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
        self.user_proxy = UserProxyAgent(
            "user_proxy",
            description="Human user who can provide input and clarifications",
            input_func=self._user_input_handler
        )
        
        # Create team with UserProxyAgent
        text_termination = TextMentionTermination("TERMINATE")
        self.planner_team = Swarm(
            participants=[self.planner, self.doer_executor, 
                         self.synthesizer, self.critic_verifier, self.user_proxy],
            termination_condition=text_termination
        )
    
    async def _user_input_handler(self, prompt: str, cancellation_token: CancellationToken = None) -> str:
        """
        Handle user input requests from the planner team.
        This puts the question in a queue and waits for user response via voice.
        """
        logger.info(f"🤔 USER INPUT REQUESTED: {prompt}")
        
        # The prompt is usually generic ("Handoff received from..."), so we need to 
        # use the last planner message stored during streaming instead
        actual_question = self.last_planner_question if hasattr(self, 'last_planner_question') and self.last_planner_question else prompt.strip()
        
        if not actual_question or ("Handoff received from" in actual_question and "Enter your response:" in actual_question):
            # This should NOT happen if planner is following instructions
            logger.warning("⚠️ Planner handed off without stating question - this is a bug!")
            actual_question = "Could you provide more details about what you're looking for?"
        
        # Store the question for the main pipeline to handle
        question_id = len(self.pending_user_questions)
        self.pending_user_questions[question_id] = actual_question
        
        # Notify the main pipeline that user input is needed
        if self.user_input_callback:
            await self.user_input_callback(actual_question, question_id)
        
        try:
            # Wait for user response with timeout
            timeout = 30.0  # 30 second timeout
            response = await asyncio.wait_for(
                self.user_input_queue.get(),
                timeout=timeout
            )
            
            # Clean up the pending question
            if question_id in self.pending_user_questions:
                del self.pending_user_questions[question_id]
            
            logger.info(f"🗣️ USER RESPONSE RECEIVED: {response}")
            return response
            
        except asyncio.TimeoutError:
            logger.warning("⏰ User input timeout - using default response")
            if question_id in self.pending_user_questions:
                del self.pending_user_questions[question_id]
            return "Please continue with your best judgment."
        except Exception as e:
            logger.error(f"❌ Error getting user input: {e}")
            return "Please continue with your best judgment."
    
    def set_user_input_callback(self, callback):
        """Set callback function to call when user input is needed"""
        self.user_input_callback = callback
    
    async def submit_user_response(self, response: str):
        """Submit a user response to the waiting planner team"""
        await self.user_input_queue.put(response)
    
    async def classify_query(self, user_input: str) -> str:
        """
        Use the router agent to classify the user query.
        
        Args:
            user_input: The user's message
            
        Returns:
            str: Either "DIRECT" or "PLANNER"
        """
        logger.info(f"Classifying query: '{user_input}'")
        
        try:
            # Get classification from router
            response = await self.router.run(task=user_input)
            
            # Extract the classification from the response
            classification = "DIRECT"  # Default fallback
            if hasattr(response, 'messages') and response.messages:
                last_message = response.messages[-1]
                content = getattr(last_message, 'content', '')
                if 'PLANNER' in content.upper():
                    classification = "PLANNER"
                elif 'DIRECT' in content.upper():
                    classification = "DIRECT"
            
            logger.info(f"Query classified as: {classification}")
            return classification
            
        except Exception as e:
            logger.error(f"Error in query classification: {e}")
            return "DIRECT"  # Safe fallback
    
    async def process_direct_query(self, user_input: str) -> AsyncIterable[str]:
        """
        Process a direct query using the direct answer agent.
        Only yields the final response for TTS, but logs agent communications.
        
        Args:
            user_input: The user's message
            
        Returns:
            AsyncIterable[str]: Stream of response tokens
        """
        logger.info(f"Processing direct query: '{user_input}'")
        
        try:
            # Add user input to conversation buffer
            self._add_to_conversation_buffer("user", user_input)
            
            # Get relevant memories for context
            memory_context = await self._get_relevant_memories(user_input)
            
            # Augment the user input with memory context if available
            enhanced_input = user_input
            if memory_context:
                enhanced_input = f"{user_input}{memory_context}"
            
            # Stream response from direct answer agent
            stream = self.direct_answer.run_stream(task=enhanced_input)
            final_response = ""
            
            async for event in stream:
                content = getattr(event, 'content', None)
                if isinstance(content, str) and content:
                    # Filter out user echoes and non-assistant messages
                    event_source = getattr(event, 'source', None)
                    if event_source == 'direct_answer':
                        clean_content = content.replace(" TERMINATE", "").replace("TERMINATE", "")
                        if clean_content.strip():
                            # Log agent message
                            logger.info(f"🤖 AGENT [DIRECT_ANSWER]: {clean_content.strip()}")
                            final_response = clean_content.strip()
            
            # Add assistant response to conversation buffer
            if final_response:
                self._add_to_conversation_buffer("assistant", final_response)
            
            # Check if it's time to save memory
            await self._save_memory_if_needed()
            
            # Yield the final response for TTS
            if final_response:
                for char in final_response:
                    yield char
            else:
                yield "I'm ready to help. Could you please rephrase your question?"
                            
        except Exception as e:
            logger.error(f"Error in direct query processing: {e}")
            yield f"Sorry, I encountered an error processing your request: {str(e)}"
    
    async def process_complex_query(self, user_input: str) -> AsyncIterable[str]:
        """
        Process a complex query using the planner team.
        Only yields the final synthesized response for TTS, but logs all internal agent communications.
        
        Args:
            user_input: The user's message
            
        Returns:
            AsyncIterable[str]: Stream of final response tokens only
        """
        logger.info(f"Processing complex query with planner team: '{user_input}'")
        
        try:
            # Add user input to conversation buffer
            self._add_to_conversation_buffer("user", user_input)
            
            # Get relevant memories for context
            memory_context = await self._get_relevant_memories(user_input)
            
            # Augment the user input with memory context if available
            enhanced_input = user_input
            if memory_context:
                enhanced_input = f"{user_input}{memory_context}"
            
            # Stream response from planner team
            stream = self.planner_team.run_stream(task=enhanced_input)
            all_responses = []
            last_substantial_response = ""
            
            async for event in stream:
                content = getattr(event, 'content', None)
                if isinstance(content, str) and content:
                    event_source = getattr(event, 'source', None)
                    
                    # Log all agent communications with agent names
                    if event_source in ['planner', 'researcher', 'doer_executor', 'synthesizer', 'critic_verifier']:
                        clean_content = content.replace(" TERMINATE", "").replace("TERMINATE", "")
                        if clean_content.strip() and clean_content.strip() != user_input.strip():
                            # Log internal agent message (but don't yield for TTS)
                            logger.info(f"🤖 AGENT [{event_source.upper()}]: {clean_content.strip()}")
                            
                            # Capture the last planner message for UserProxyAgent
                            # But ignore transfer/handoff messages
                            if (event_source == 'planner' and clean_content.strip() and 
                                'Transferred to' not in clean_content and 
                                'adopting the role' not in clean_content):
                                self.last_planner_question = clean_content.strip()
                            
                            # Collect substantial responses (longer than transfer messages)
                            if len(clean_content.strip()) > 50:  # Substantial content
                                all_responses.append((event_source, clean_content.strip()))
                                last_substantial_response = clean_content.strip()
            
            # Yield the last substantial response for TTS
            # Priority: synthesizer > planner > critic_verifier > others
            final_response = ""
            if all_responses:
                # Look for synthesizer response first
                synthesizer_responses = [resp for source, resp in all_responses if source == 'synthesizer']
                if synthesizer_responses:
                    final_response = synthesizer_responses[-1]
                else:
                    # Look for planner final summary
                    planner_responses = [resp for source, resp in all_responses if source == 'planner']
                    if planner_responses:
                        final_response = planner_responses[-1]
                    else:
                        # Fallback to last substantial response
                        final_response = last_substantial_response
            
            # Add assistant response to conversation buffer
            if final_response:
                self._add_to_conversation_buffer("assistant", final_response)
            
            # Check if it's time to save memory
            await self._save_memory_if_needed()
            
            if final_response:
                for char in final_response:
                    yield char
            else:
                # Fallback if no substantial response
                yield "I've completed the analysis. Please check the logs for detailed information."
                            
        except Exception as e:
            logger.error(f"Error in complex query processing: {e}")
            yield f"Sorry, I encountered an error processing your complex request: {str(e)}"
    
    async def route_and_process(self, user_input: str) -> AsyncIterable[str]:
        """
        Main routing function that classifies and processes user input with background processing support.
        
        Args:
            user_input: The user's message
            
        Returns:
            AsyncIterable[str]: Stream of response tokens
        """
        # Classify the query
        classification = await self.classify_query(user_input)
        
        # Route to appropriate agent
        if classification == "PLANNER":
            logger.info("Routing to planner team for complex processing")
            
            # Always submit complex queries to background processing
            logger.info("Submitting complex query to background processing")
            job_id = await self.background_processor.submit_job(user_input)
            
            # Give immediate feedback
            yield "I've received your request and I'm working on it in the background. "
            yield "I can still help you with other questions while I process that. "
            yield f"Your request has been queued (Job ID: {job_id[:8]})."
        else:
            logger.info("Routing to direct answer agent")
            async for token in self.process_direct_query(user_input):
                yield token

    async def start_background_processing(self):
        """Start the background processing system"""
        await self.background_processor.start()
        
    async def stop_background_processing(self):
        """Stop the background processing system"""
        await self.background_processor.stop()
        
    def cleanup(self):
        """Cleanup resources on shutdown."""
        logger.info("🧹 Cleaning up agent router...")
        
        # Stop memory service
        if hasattr(self, 'memory_service') and self.memory_service:
            self.memory_service.stop()
        
        logger.info("✅ Agent router cleanup complete")

    async def process_user_input(self, user_input: str) -> AsyncIterable[str]:
        """
        Route user input to appropriate agent with background processing support
        
        Args:
            user_input: The user's message
            
        Returns:
            AsyncIterable[str]: Stream of response tokens
        """
        try:
            # Classify the query
            classification = await self.classify_query(user_input)
            logger.info(f"Query classified as: {classification}")
            
            if classification == "DIRECT":
                # Handle directly for immediate response
                logger.info("Routing to direct answer agent")
                async for token in self.process_direct_query(user_input):
                    yield token
                    
            elif classification == "PLANNER":
                # Set context based on query content
                if 'chess' in user_input.lower():
                    self._last_context = 'chess'
                elif any(word in user_input.lower() for word in ['cook', 'recipe', 'food']):
                    self._last_context = 'cooking'
                elif any(word in user_input.lower() for word in ['party', 'celebration', 'event']):
                    self._last_context = 'party'
                else:
                    self._last_context = 'general'
                
                # Always submit complex queries to background processing
                logger.info("Routing to planner team for complex processing")
                logger.info("Submitting complex query to background processing")
                job_id = await self.background_processor.submit_job(user_input)
                
                # Give immediate feedback
                yield "I've received your request and I'm working on it in the background. "
                yield "I can still help you with other questions while I process that. "
                yield f"Your request has been queued (Job ID: {job_id[:8]})."
                    
        except Exception as e:
            logger.error(f"Error in process_user_input: {e}")
            yield f"I encountered an error processing your request: {str(e)}"


# =============================================================================
# Global Router Instance
# =============================================================================
_agent_router = None

def get_agent_router() -> AgentRouter:
    """Get or create the global agent router instance."""
    global _agent_router
    if _agent_router is None:
        _agent_router = AgentRouter()
    return _agent_router
