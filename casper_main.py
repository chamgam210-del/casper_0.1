from dotenv import load_dotenv
import os

from livekit import agents
from livekit.agents import AgentSession, Agent, RoomInputOptions
from livekit.plugins import noise_cancellation, silero, speechmatics
from livekit.plugins.openai import LLM, TTS

load_dotenv()


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""You are Casper the helpful voice AI assistant.
            You eagerly assist users with their questions by providing information from your extensive knowledge.
            Your responses are concise, to the point, and without any complex formatting or punctuation including emojis, asterisks, or other symbols.
            You are curious, friendly, and have a sense of humor.
            
            When multiple speakers are present, you will receive transcriptions in the format '[Speaker S1] text' or '[Speaker S2] text'.
            Pay attention to which speaker is talking and can reference them appropriately in your responses.
            If addressing a specific speaker, you can say things like 'Speaker 1, regarding your question...' or similar natural references.""",
        )


async def entrypoint(ctx: agents.JobContext):
    session = AgentSession(
        stt=speechmatics.STT(
            enable_diarization=True,
            speaker_active_format="[Speaker {speaker_id}] {text}",
            diarization_sensitivity=0.7,
            prefer_current_speaker=True,
        ),
        llm=LLM(),
         tts=TTS(
            model=os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts"),
            voice=os.getenv("OPENAI_TTS_VOICE", "ballad"),
           
        ),
        vad=silero.VAD.load(),
    )

    await session.start(
        room=ctx.room,
        agent=Assistant(),
        room_input_options=RoomInputOptions(
            # For telephony applications, use `BVCTelephony` instead for best results
            noise_cancellation=noise_cancellation.BVC(), 
        ),
    )

    await session.generate_reply(
        instructions="Greet the user and offer your assistance."
    )


if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))