# Named Task Tracking - Quick Reference

## What Was Implemented

A system that names planner tasks and routes user responses back to active tasks instead of creating new conversations.

## Key Features

1. **LLM-Based Task Naming**: "Book movie tickets" → "Movie Booking"
2. **Active Task Detection**: Checks if user input relates to ongoing tasks
3. **Smart Routing**: Routes to active task instead of DIRECT/new PLANNER
4. **Automatic Cleanup**: Removes tasks when completed or failed

## Usage Example

```
User: "Book movie tickets for Landmark Cinemas"
├─ System generates name: "Movie Booking"
├─ System stores task: {name, query, timestamp}
└─ System: "I'll work on movie booking for you."

Planner: "Which movie would you like?"

User: "Kill Bill at 7 PM"
├─ System checks: Does this relate to "Movie Booking"? → YES
├─ System routes to active task (not direct answer)
└─ Planner continues: "Kill Bill is at 7 PM and 9:30 PM..."
```

## Code Locations

| Feature | File | Line | Method |
|---------|------|------|--------|
| Task storage | `agent_router.py` | ~148 | `self.active_tasks = {}` |
| Task naming | `agent_router.py` | ~885 | `generate_task_name()` |
| Relevance check | `agent_router.py` | ~912 | `check_active_task_relevance()` |
| Task creation | `agent_router.py` | ~1044 | `handle_planner_query()` |
| Task cleanup | `agent_router.py` | ~1072 | `_run_planner_in_background()` |
| Routing logic | `agent_router.py` | ~1360 | `process_user_input()` |

## Log Indicators

Look for these in logs:

```bash
# Task created
📝 Generated task name: 'Movie Booking'
🚀 Starting task 'Movie Booking' (ID: task_1_1733748250)

# Related input detected
🎯 User input relates to active task: 'Movie Booking'
📨 Routing to active task instead of creating new conversation
📬 Queued input for active task: Kill Bill at 7 PM

# Task completed
✅ Task 'Movie Booking' completed and removed from active tasks

# Task failed
❌ Task 'Movie Booking' failed and removed from active tasks

# New request (not related)
💭 User input is a new request (not related to active tasks)
```

## Testing

```bash
# View branch
git branch
# Should show: feature/named-task-tracking

# View commits
git log --oneline -3
# Should show:
# 7228557 docs: Add implementation summary for named task tracking
# 3ca810f feat: Add named task tracking to prevent conversation fragmentation
# 7b30361 fix: Prevent TaskResult error and wrong agent selection

# Test locally (mock version)
python test_task_tracking.py
```

## Next Steps for Production Testing

1. **Start Casper with new branch**:
   ```bash
   # Switch to the new branch if not already on it
   git checkout feature/named-task-tracking
   
   # Run Casper
   python casper_main.py
   ```

2. **Test movie booking scenario**:
   ```
   You: "Book movie tickets at Whitby Landmark Cinemas"
   [Check logs for: "📝 Generated task name"]
   
   Casper: "Which movie would you like?"
   You: "Kill Bill at 7 PM"
   [Check logs for: "🎯 User input relates to active task"]
   [Verify: NOT routed to direct answer]
   ```

3. **Monitor for issues**:
   - Task names too generic? → Tune `generate_task_name()` prompt
   - False negatives (related input not detected)? → Tune `check_active_task_relevance()` prompt
   - False positives (unrelated input matched)? → Adjust relevance threshold

4. **Performance check**:
   - Task naming should add ~100ms
   - Relevance checking should add ~100ms
   - Total overhead: ~200ms (acceptable for improved UX)

## Rollback Plan

If issues occur:

```bash
# Switch back to previous branch
git checkout feature/mcp-integration

# Or merge this branch but revert specific commit
git revert 3ca810f
```

## Files to Review

- **Implementation**: `agent_router.py` (search for "generate_task_name")
- **Documentation**: `docs/TASK_TRACKING.md`
- **Summary**: `IMPLEMENTATION_SUMMARY.md`
- **Test**: `test_task_tracking.py` (local only)

## Common Issues & Solutions

| Issue | Cause | Solution |
|-------|-------|----------|
| Task not detected | Relevance prompt too strict | Adjust LLM prompt in `check_active_task_relevance()` |
| Wrong task matched | Multiple similar tasks | Add task recency weighting |
| Tasks not cleaned up | Exception before cleanup | Add try/finally blocks |
| Task names too long | LLM generates sentences | Reduce max_tokens in `generate_task_name()` |

## Integration Points

This feature integrates with:
- ✅ **Router classification**: Happens after active task check
- ✅ **User input queue**: Used to send input to active tasks
- ✅ **Planner team**: Receives queued input
- ✅ **Memory system**: Unaffected
- ✅ **Multi-user**: Compatible with speaker tracking

---

**Branch**: `feature/named-task-tracking`  
**Status**: ✅ Ready for production testing  
**Breaking**: ❌ No breaking changes
