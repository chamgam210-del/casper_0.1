#!/usr/bin/env python3
"""Debug speaker identification and memory isolation"""

# Simple test to verify speaker mapping
speaker_map = {}

def set_speaker(speaker_id, name):
    speaker_map[speaker_id] = name
    print(f"✅ Set {speaker_id} = {name}")
    print(f"📋 Current map: {speaker_map}")

def get_speaker(speaker_id):
    name = speaker_map.get(speaker_id, f"Speaker_{speaker_id}")
    print(f"🔍 Get {speaker_id} → {name}")
    return name

# Simulate conversation
print("\n=== Simulation ===")
set_speaker("S1", "Chamath")
set_speaker("S2", "Sarah")
set_speaker("S3", "Bob")

print("\n=== Lookups ===")
get_speaker("S1")  # Should be Chamath
get_speaker("S2")  # Should be Sarah
get_speaker("S3")  # Should be Bob
get_speaker("S4")  # Should be Speaker_S4

print("\n=== Change S1 ===")
set_speaker("S1", "NewName")
get_speaker("S1")  # Should be NewName
get_speaker("S2")  # Should still be Sarah
