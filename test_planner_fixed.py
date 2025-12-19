#!/usr/bin/env python3
"""Test the fixed planner team with web_searcher."""

import asyncio
from agent_router import get_agent_router

async def main():
    print("Initializing router...")
    router = get_agent_router()
    await router.initialize()
    
    print("\n" + "="*80)
    print("TESTING: Search for movie times at Landmark Whitby")
    print("="*80 + "\n")
    
    async for response in router.handle_planner_query('Search for movie times at Landmark Whitby'):
        print(f"\n{'='*80}")
        print("FINAL RESPONSE:")
        print("="*80)
        print(response)
        print("="*80 + "\n")
        break
    
    print("Cleaning up...")
    await router.cleanup()
    print("TEST COMPLETE!")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nTest interrupted by user")
    except Exception as e:
        print(f"\nTest failed with error: {e}")
        import traceback
        traceback.print_exc()
