# Casper - Voice AI Assistant with Memory

A sophisticated voice-based AI assistant built with LiveKit, AutoGen, and Mem0, featuring:
- 🎙️ Real-time voice interaction with speaker diarization
- 🧠 Long-term memory with graph relationships (Mem0)
- 🤖 Multi-agent collaboration (AutoGen)
- 👥 Multi-user support with personalized memories
- 🔍 Intelligent query routing (DIRECT vs PLANNER)

## Features

- **Voice Interface**: LiveKit with Speechmatics STT and OpenAI TTS
- **Speaker Diarization**: Automatic speaker detection and identification
- **Memory System**: 
  - Vector embeddings (ChromaDB)
  - Knowledge graph (Kuzu)
  - Per-user memory isolation
- **Agent Teams**:
  - Router: Classifies queries as DIRECT or PLANNER
  - DirectAnswer: Handles simple queries with memory context
  - PlannerTeam: 4-agent swarm for complex tasks (planner, executor, synthesizer, verifier)

## Prerequisites

- Python 3.12+
- UV package manager
- API Keys:
  - OpenAI (required)
  - Speechmatics (required for STT)

## Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd casper
   ```

2. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env and add your API keys
   ```

3. **Install dependencies**
   ```bash
   uv sync
   ```

## Usage

### Run the voice agent

```bash
uv run python casper_main.py dev
```

The agent will:
1. Start listening for voice input
2. Detect speakers automatically
3. Ask for names after 2 utterances from unknown speakers
4. Store personalized memories for each user

### Shutdown

- **First Ctrl+C**: Graceful shutdown (15s timeout)
- **Second Ctrl+C**: Force immediate exit

Auto-exits after 15 seconds if hung.

## Memory Tools

### View all memories (vector + graph)
```bash
uv run python view_all_memories.py
```

### View graph relationships only
```bash
uv run python view_graph_memory.py view
uv run python view_graph_memory.py view S1  # Specific user
```

### Interactive graph visualization
```bash
uv run python visualize_graph.py
# Opens memory_graph_visualization.html
```

### Clear all memories
```bash
rm -rf memory_db && mkdir -p memory_db
```

## Architecture

```
casper_main.py          # Main LiveKit agent with STT/TTS
├── autogen_bridge.py   # Speaker management & AutoGen routing
└── agent_router.py     # Query classification & agent orchestration
    ├── DirectAnswer    # Simple query handler
    └── PlannerTeam     # Multi-agent swarm
        ├── planner     # Task decomposition
        ├── doer        # Execution
        ├── synthesizer # Response generation
        └── critic      # Quality verification

memory_service.py       # Async memory writes (background thread)
└── Mem0               # Memory interface
    ├── ChromaDB       # Vector embeddings
    └── Kuzu           # Knowledge graph
```

## Configuration

Key settings in `casper_main.py`:

### VAD (Voice Activity Detection)
```python
activation_threshold=0.3  # Sensitivity (lower = more sensitive)
min_speech_duration=0.05  # Minimum speech to detect
```

### STT (Speech-to-Text)
```python
operating_point="enhanced"     # Accuracy level
diarization_sensitivity=0.3    # Speaker switching sensitivity
prefer_current_speaker=True    # Reduce false speaker switches
```

### Memory
- Graph extraction: Only from user statements (not AI responses)
- Speaker threshold: 2 utterances before asking for name
- Per-user memory isolation with speaker IDs (S1, S2, etc.)

## Development

### Project Structure
```
casper/
├── casper_main.py              # Main entry point
├── autogen_bridge.py           # Speaker & routing bridge
├── agent_router.py             # Agent orchestration
├── memory_service.py           # Background memory service
├── team_handoff.py             # Background task processor
├── view_all_memories.py        # Memory inspection tool
├── view_graph_memory.py        # Graph inspection tool
├── visualize_graph.py          # Interactive visualization
├── test_*.py                   # Test files
├── memory_db/                  # Memory databases (gitignored)
│   ├── chroma_db/              # Vector store
│   ├── kuzu_graph.db           # Knowledge graph
│   └── mem0_history.db         # Memory history
└── .env                        # API keys (gitignored)
```

### Testing

Run multi-user tests:
```bash
uv run python test_multi_user.py
```

Debug speaker detection:
```bash
uv run python debug_speakers.py
```

## Troubleshooting

### "STT.__init__() got unexpected keyword"
- Check Speechmatics plugin version compatibility
- Remove unsupported parameters from STT config

### Shutdown hangs
- First Ctrl+C triggers graceful shutdown
- Wait 15s for auto-timeout
- Press Ctrl+C again to force exit

### Speaker names mixed up
- Delete memory database: `rm -rf memory_db`
- Speak clearly for name detection
- Check patterns match in `casper_main.py` lines 209-213

### Poor transcription
- Adjust VAD threshold (lower = more sensitive)
- Speak in quiet environment
- Check microphone quality

## License

[Add your license here]

## Contributing

[Add contribution guidelines]

## Acknowledgments

- [LiveKit](https://livekit.io/) - Real-time voice infrastructure
- [AutoGen](https://microsoft.github.io/autogen/) - Multi-agent framework
- [Mem0](https://mem0.ai/) - Memory layer with graph support
