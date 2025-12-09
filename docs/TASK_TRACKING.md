# Named Task Tracking Feature

## Overview

The Named Task Tracking feature prevents the system from creating new conversations when users are responding to questions from active planner tasks. Instead, user responses are routed back to the appropriate active task.

## Problem Solved

**Before this feature:**
```
User: "Book movie tickets for Landmark Cinemas"
→ System: Creates "Movie Booking" task
Planner: "Which movie would you like?"
User: "Kill Bill. What time is it playing?"
→ System: Routes to DIRECT answer (wrong!)
→ Direct agent: "Check the website for showtimes" (unhelpful)
```

**After this feature:**
```
User: "Book movie tickets for Landmark Cinemas"
→ System: Creates "Movie Booking" task (named via LLM)
Planner: "Which movie would you like?"
User: "Kill Bill. What time is it playing?"
→ System: Detects relation to active "Movie Booking" task
→ Routes input back to active planner task
→ Planner: Continues booking flow (correct!)
```

## How It Works

### 1. Task Naming
When a planner task starts, the system generates a concise name using LLM:

```python
task_name = await self.generate_task_name(user_input)
# Example: "Book movie tickets..." → "Movie Booking"
```

### 2. Task Storage
Each active planner task is stored with metadata:

```python
self.active_tasks[task_id] = {
    "name": "Movie Booking",
    "query": "Book movie tickets for Landmark Cinemas",
    "started_at": datetime.now()
}
```

### 3. Relevance Checking
Before routing new user input, the system checks if it relates to any active task:

```python
related_task_id = await self.check_active_task_relevance(user_input)

if related_task_id:
    # Route to active task instead of creating new conversation
    await self.user_input_queue.put(user_input)
else:
    # Normal routing (DIRECT or PLANNER)
    classification = await self.classify_query(user_input)
```

### 4. Task Cleanup
Tasks are removed when completed or failed:

```python
# On success
if task_id in self.active_tasks:
    del self.active_tasks[task_id]

# On failure
if task_id in self.active_tasks:
    del self.active_tasks[task_id]
```

## Implementation Details

### Key Methods

**`generate_task_name(user_query: str) -> str`**
- Uses fast router model (gpt-4o-mini) to generate 2-4 word task names
- Falls back to first 3 words if LLM fails
- Max tokens: 20 (fast response)

**`check_active_task_relevance(user_input: str) -> Optional[str]`**
- Returns task_id if user input relates to an active task
- Returns None if it's a new request
- Uses LLM to determine relevance with task context

**`handle_planner_query(user_input: str)`**
- Generates task name before starting planner
- Stores task in `self.active_tasks` dictionary
- Acknowledges with: "I'll work on {task_name} for you."

**`_run_planner_in_background(user_input, task_id, task_name)`**
- Accepts task tracking parameters
- Removes task from active_tasks on completion/failure

**`process_user_input(user_input, speaker_id, speaker_name)`**
- NEW: Checks active task relevance before classification
- Routes to active task if relevant
- Uses normal routing otherwise

### Data Structure

```python
self.active_tasks = {
    "task_1_1733748123": {
        "name": "Movie Booking",
        "query": "Book movie tickets for Landmark Cinemas",
        "started_at": datetime(2024, 12, 9, 12, 15, 23)
    },
    "task_2_1733748156": {
        "name": "Web Search",
        "query": "Search for Python tutorials",
        "started_at": datetime(2024, 12, 9, 12, 15, 56)
    }
}
```

## User Experience Improvements

### Natural Acknowledgment
Users get meaningful feedback:
- Before: "I'll work on that for you."
- After: "I'll work on movie booking for you."

### Context Awareness
System understands conversation flow:
- User: "Book tickets"
- System: (starts "Movie Booking" task)
- User: "Kill Bill at 7 PM"
- System: (routes to active task, not new conversation)

### Multi-Task Support
Can track multiple concurrent tasks:
- Task 1: "Movie Booking"
- Task 2: "Restaurant Reservation"
- System routes each user input to correct task

## Testing

Run the test script to see examples:

```bash
python test_task_tracking.py
```

This demonstrates:
1. Single task tracking (movie booking scenario)
2. Multiple concurrent tasks
3. Task completion and cleanup

## Configuration

No additional configuration needed. The feature uses:
- `OPENAI_ROUTER_MODEL` (default: gpt-4o-mini) for task naming and relevance checking
- Existing user input queue for routing to active tasks

## Limitations

1. **LLM Dependency**: Task naming and relevance checking require LLM calls
   - Adds ~100ms latency per user input
   - Uses fast model to minimize cost

2. **Simple Matching**: Current implementation uses keyword-based matching in mock
   - Production uses LLM for more intelligent matching
   - May need tuning for edge cases

3. **Single Queue**: All tasks share one user input queue
   - Works for current architecture (one active planner at a time)
   - May need per-task queues for true concurrency

## Future Enhancements

1. **Task Priority**: Allow marking tasks as urgent/background
2. **Task Switching**: "Switch to task X" command
3. **Task History**: "What tasks did I complete today?"
4. **Task Persistence**: Save tasks across sessions
5. **Task Visualization**: Show active tasks in UI

## Migration Notes

This is a **non-breaking change**. Existing functionality continues to work:
- Direct answers: No change
- Planner tasks: Enhanced with naming and tracking
- Memory system: No change
- Multi-user: Compatible with speaker tracking

## Example Logs

```
2024-12-09 12:17:30 - INFO - 📝 Generated task name: 'Movie Booking'
2024-12-09 12:17:30 - INFO - 🚀 Starting task 'Movie Booking' (ID: task_1_1733748250)
2024-12-09 12:17:45 - INFO - 🎯 User input relates to active task: 'Movie Booking'
2024-12-09 12:17:45 - INFO - 📨 Routing to active task instead of creating new conversation
2024-12-09 12:17:45 - INFO - 📬 Queued input for active task: Kill Bill at 7 PM
2024-12-09 12:18:05 - INFO - ✅ Task 'Movie Booking' completed and removed from active tasks
```
