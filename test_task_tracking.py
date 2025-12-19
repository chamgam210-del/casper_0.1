"""
Test script for task tracking feature.

This demonstrates how the task tracking system works:
1. When a planner job starts, it gets named by LLM
2. When user speaks again, system checks if it relates to active task
3. If related, routes to active task instead of creating new job
"""

import asyncio
from datetime import datetime

# Mock implementation to test the logic
class MockTaskTracker:
    def __init__(self):
        self.active_tasks = {}
        self.router_model = "gpt-4o-mini"
    
    async def generate_task_name(self, user_query: str) -> str:
        """Simulate LLM task naming."""
        # In real implementation, this calls OpenAI
        # For testing, use simple keyword extraction
        query_lower = user_query.lower()
        
        if "movie" in query_lower or "ticket" in query_lower or "cinema" in query_lower:
            return "Movie Booking"
        elif "search" in query_lower or "find" in query_lower:
            return "Web Search"
        elif "file" in query_lower or "document" in query_lower:
            return "File Management"
        else:
            # Fallback to first few words
            words = user_query.split()[:3]
            return " ".join(words).capitalize()
    
    async def check_active_task_relevance(self, user_input: str) -> str:
        """Check if user input relates to active task."""
        if not self.active_tasks:
            return None
        
        # Simulate LLM checking relevance
        user_lower = user_input.lower()
        
        for task_id, info in self.active_tasks.items():
            task_name_lower = info['name'].lower()
            task_query_lower = info['query'].lower()
            
            # Simple keyword matching (real version uses LLM)
            keywords_in_name = task_name_lower.split()
            keywords_in_query = task_query_lower.split()[:5]
            
            # Check if user input shares keywords
            for keyword in keywords_in_name + keywords_in_query:
                if len(keyword) > 3 and keyword in user_lower:
                    print(f"🎯 User input relates to active task: '{info['name']}'")
                    return task_id
        
        print(f"💭 User input is a new request (not related to active tasks)")
        return None
    
    async def start_task(self, user_query: str):
        """Start a new planner task."""
        # Generate task name
        task_name = await self.generate_task_name(user_query)
        
        # Create task ID
        task_id = f"task_{len(self.active_tasks) + 1}_{int(datetime.now().timestamp())}"
        
        # Store task
        self.active_tasks[task_id] = {
            "name": task_name,
            "query": user_query,
            "started_at": datetime.now()
        }
        
        print(f"🚀 Starting task '{task_name}' (ID: {task_id})")
        print(f"   Query: {user_query}")
        return task_id, task_name
    
    async def complete_task(self, task_id: str):
        """Complete and remove a task."""
        if task_id in self.active_tasks:
            task_name = self.active_tasks[task_id]['name']
            del self.active_tasks[task_id]
            print(f"✅ Task '{task_name}' completed and removed")
    
    def show_active_tasks(self):
        """Display all active tasks."""
        if not self.active_tasks:
            print("📋 No active tasks")
        else:
            print(f"📋 Active tasks ({len(self.active_tasks)}):")
            for task_id, info in self.active_tasks.items():
                elapsed = (datetime.now() - info['started_at']).seconds
                print(f"   - {info['name']} ({elapsed}s ago): {info['query'][:50]}...")


async def test_scenario():
    """Test the movie booking scenario from the user's log."""
    tracker = MockTaskTracker()
    
    print("\n" + "="*70)
    print("SCENARIO: Movie Booking at Whitby Landmark Cinemas")
    print("="*70 + "\n")
    
    # User starts booking
    print("👤 USER: Book movie tickets for Landmark Cinemas")
    task_id, task_name = await tracker.start_task("Book movie tickets for Landmark Cinemas")
    tracker.show_active_tasks()
    print()
    
    # Planner asks which location
    print("🤖 PLANNER: Which location would you like?")
    print()
    
    # User responds with location
    print("👤 USER: Let's do Whitby")
    related = await tracker.check_active_task_relevance("Let's do Whitby")
    if related:
        print(f"📨 Routing to active task instead of creating new conversation")
    tracker.show_active_tasks()
    print()
    
    # Planner asks which movie
    print("🤖 PLANNER: Which movie: Dhurandhar, Five Nights at Freddy's 2, Hamnet...")
    print()
    
    # User responds with movie choice
    print("👤 USER: Okay, okay, let's do kill Bill. What time is it playing?")
    related = await tracker.check_active_task_relevance("Okay, okay, let's do kill Bill. What time is it playing?")
    if related:
        print(f"📨 Routing to active task instead of creating new conversation")
    else:
        print("❌ PROBLEM: System would create NEW conversation (wrong!)")
    tracker.show_active_tasks()
    print()
    
    # What SHOULD have happened (with fix)
    print("\n" + "-"*70)
    print("WITH FIX: User input recognized as part of active 'Movie Booking' task")
    print("-"*70 + "\n")
    
    # Planner continues the booking
    print("🤖 PLANNER: Kill Bill is playing at 7:00 PM and 9:30 PM. Which time?")
    print()
    
    # User selects time
    print("👤 USER: 7:00 PM please")
    related = await tracker.check_active_task_relevance("7:00 PM please")
    if related:
        print(f"📨 Routing to active task")
    tracker.show_active_tasks()
    print()
    
    # Booking completes
    print("🤖 PLANNER: Booking confirmed for Kill Bill at 7:00 PM!")
    await tracker.complete_task(task_id)
    tracker.show_active_tasks()
    print()
    
    print("="*70)
    print("TEST COMPLETE")
    print("="*70)


async def test_multiple_tasks():
    """Test with multiple concurrent tasks."""
    tracker = MockTaskTracker()
    
    print("\n" + "="*70)
    print("SCENARIO: Multiple Concurrent Tasks")
    print("="*70 + "\n")
    
    # Start task 1
    print("👤 USER: Search for Python tutorials")
    task1_id, _ = await tracker.start_task("Search for Python tutorials")
    tracker.show_active_tasks()
    print()
    
    # Start task 2
    print("👤 USER: Book a table at restaurant")
    task2_id, _ = await tracker.start_task("Book a table at restaurant")
    tracker.show_active_tasks()
    print()
    
    # User talks about task 1
    print("👤 USER: I want beginner level Python courses")
    related = await tracker.check_active_task_relevance("I want beginner level Python courses")
    if related:
        print(f"📨 Routing to correct active task")
    tracker.show_active_tasks()
    print()
    
    # User talks about task 2
    print("👤 USER: Make it for 6 PM on Friday")
    related = await tracker.check_active_task_relevance("Make it for 6 PM on Friday")
    if related:
        print(f"📨 Routing to correct active task")
    tracker.show_active_tasks()
    print()
    
    # Complete both tasks
    await tracker.complete_task(task1_id)
    await tracker.complete_task(task2_id)
    tracker.show_active_tasks()
    
    print("\n" + "="*70)
    print("TEST COMPLETE")
    print("="*70)


if __name__ == "__main__":
    print("\n🧪 TASK TRACKING SYSTEM TEST\n")
    
    # Run scenario tests
    asyncio.run(test_scenario())
    print("\n\n")
    asyncio.run(test_multiple_tasks())
