#!/usr/bin/env python3
"""
Test Multi-User Graph Memory with Diarization
==============================================
Simulates a conversation between multiple speakers to test
graph memory and relationship tracking.
"""

import asyncio
import logging
from agent_router import get_agent_router

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Silence verbose logging
logging.getLogger("autogen_core").setLevel(logging.ERROR)
logging.getLogger("autogen_agentchat").setLevel(logging.ERROR)
logging.getLogger("chromadb").setLevel(logging.WARNING)
logging.getLogger("mem0").setLevel(logging.WARNING)


async def test_multi_user_conversation():
    """Simulate a multi-user conversation with graph memory."""
    
    router = get_agent_router()
    
    print("\n" + "="*70)
    print("MULTI-USER GRAPH MEMORY TEST")
    print("="*70)
    
    # Conversation between multiple speakers
    conversations = [
        # Speaker 0 introduces themselves
        ("speaker_0", "Chamath", "Hi, my name is Chamath"),
        
        # Speaker 1 introduces themselves
        ("speaker_1", "Sarah", "Hey! I'm Sarah"),
        
        # Chamath talks about Sarah
        ("speaker_0", "Chamath", "Sarah and I are planning to play Phasmophobia tonight"),
        
        # Sarah responds
        ("speaker_1", "Sarah", "Yeah! I'm excited. Chamath is really good at that game"),
        
        # Third person joins
        ("speaker_2", "Alex", "I'll join too! My name is Alex. Have you guys met my dog Leo?"),
        
        # Chamath responds
        ("speaker_0", "Chamath", "No, I haven't met Leo yet. What kind of dog is he?"),
        
        # Alex answers
        ("speaker_2", "Alex", "Leo is a Shih Tzu, he's 12 years old"),
        
        # Sarah asks about weather
        ("speaker_1", "Sarah", "BTW, do we know if it's going to rain tonight?"),
        
        # Query to test graph - Chamath asks
        ("speaker_0", "Chamath", "Who else is in this conversation?"),
        
        # Query to test memory - Sarah asks
        ("speaker_1", "Sarah", "What did Chamath say about the game we're playing?"),
        
        # Query to test cross-user memory - Alex asks
        ("speaker_2", "Alex", "What do you remember about Sarah?"),
    ]
    
    print("\n🎬 Starting Multi-User Conversation Simulation...")
    print("="*70)
    
    for speaker_id, speaker_name, text in conversations:
        print(f"\n🎤 [{speaker_name} (ID: {speaker_id})]: {text}")
        
        # Process through agent router with speaker context
        response_parts = []
        async for token in router.process_user_input(
            text,
            speaker_id=speaker_id,
            speaker_name=speaker_name
        ):
            response_parts.append(token)
        
        response = "".join(response_parts)
        print(f"🤖 [Casper]: {response}")
        
        # Small delay between messages
        await asyncio.sleep(0.5)
    
    # Print conversation graph
    print("\n" + "="*70)
    print("CONVERSATION GRAPH - Who Mentioned Whom")
    print("="*70)
    
    for speaker_id, related_ids in router.conversation_graph.items():
        speaker_name = router.all_users.get(speaker_id, speaker_id)
        related_names = [router.all_users.get(rid, rid) for rid in related_ids]
        
        if related_names:
            print(f"👤 {speaker_name} mentioned: {', '.join(related_names)}")
        else:
            print(f"👤 {speaker_name} (no mentions of other speakers)")
    
    # Print all users
    print("\n" + "="*70)
    print("ALL SPEAKERS IN CONVERSATION")
    print("="*70)
    
    for speaker_id, speaker_name in router.all_users.items():
        print(f"  {speaker_id}: {speaker_name}")
    
    print("\n" + "="*70)
    print("✅ Multi-User Test Complete!")
    print("="*70)
    print("\n💡 Check the Kuzu graph database with:")
    print("   uv run python view_graph_memory.py view")
    print("\n💡 You should see relationships like:")
    print("   - chamath --[mentioned]--> sarah")
    print("   - sarah --[mentioned]--> chamath")
    print("   - alex --[mentioned]--> leo")
    print("="*70 + "\n")


if __name__ == "__main__":
    try:
        asyncio.run(test_multi_user_conversation())
    finally:
        # Ensure background memory service is stopped cleanly
        try:
            router = None
            from agent_router import get_agent_router
            router = get_agent_router()
            # call cleanup to stop memory worker
            router.cleanup()
        except Exception:
            pass
