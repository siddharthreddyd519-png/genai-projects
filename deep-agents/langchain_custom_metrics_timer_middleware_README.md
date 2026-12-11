# Custom Metrics and Timer Middleware with LangChain

A hands-on project demonstrating how to build **class-based custom
middleware** for LangChain agents.

This middleware tracks: - Model calls - Tool calls requested - Total
token usage - Agent start and end timestamps - Total agent execution
time

## 1. Project Overview

LangChain middleware lets us run custom logic at different points in an
agent's lifecycle.

This project uses three hooks:

  -----------------------------------------------------------------------
  Hook                    When it runs            Responsibility
  ----------------------- ----------------------- -----------------------
  `before_agent()`        Once before the agent   Initialize counters and
                          starts                  record the start
                                                  timestamp

  `after_model()`         After each model        Update model calls,
                          response                tool requests, and
                                                  token usage

  `after_agent()`         Once after the agent    Record the end
                          finishes                timestamp and calculate
                                                  execution duration
  -----------------------------------------------------------------------

### Execution flow

``` text
agent.invoke()
     |
     v
before_agent()
     |-- Initialize counters
     |-- Record start_time
     |
     v
Model call
     |
     v
after_model()
     |-- Increment model_calls
     |-- Count requested tool calls
     |-- Accumulate token usage
     |
     v
Tool execution (if requested)
     |
     v
Model call / after_model() may repeat
     |
     v
after_agent()
     |-- Record end_time
     |-- Calculate execution_time
     |
     v
Final agent state
```

## 2. Tools Used

-   **Python** --- implementation language.
-   **LangChain agents** --- creates and runs the agent.
-   **LangChain middleware** --- provides lifecycle hooks.
-   **Python `time` module** --- captures timestamps and measures
    duration.
-   **python-dotenv** --- loads environment variables from `.env`.
-   **An LLM provider** --- supplies the chat model configured through
    `MODEL_NAME` and the required API key.

## 3. Custom State

The custom state extends LangChain's `AgentState`.

``` python
class MetricState(AgentState):
    model_calls: NotRequired[int]
    tool_requests: NotRequired[int]
    total_tokens: NotRequired[int]
    start_time: NotRequired[float]
    end_time: NotRequired[float]
    execution_time: NotRequired[float]
```

`AgentState` already contains the agent's messages. We extend it with
our own metric fields.

`NotRequired` means a field may be absent from the TypedDict state. The
fields are initialized when the agent starts.

`time.time()` returns a floating-point timestamp, so timestamps and
execution duration are typed as `float`.

## 4. Middleware Implementation

### Imports and model setup

``` python
import os
import time
from typing import Any
from typing_extensions import NotRequired
from dotenv import load_dotenv

from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import AgentMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

load_dotenv()

model_name = os.getenv("MODEL_NAME")
model = init_chat_model(model_name)
```

Make sure your `.env` file contains the model configuration and the API
key expected by your provider. Do not commit API keys or other secrets
to GitHub.

### Define tools

``` python
@tool
def add(a: int, b: int) -> int:
    """Add a and b."""
    return a + b


@tool
def sub(a: int, b: int) -> int:
    """Subtract b from a."""
    return a - b


@tool
def mul(a: int, b: int) -> int:
    """Multiply a and b."""
    return a * b
```

### Define the custom state and middleware

``` python
class MetricState(AgentState):
    model_calls: NotRequired[int]
    tool_requests: NotRequired[int]
    total_tokens: NotRequired[int]
    start_time: NotRequired[float]
    end_time: NotRequired[float]
    execution_time: NotRequired[float]


class MetricMiddleware(AgentMiddleware[MetricState]):
    state_schema = MetricState

    def before_agent(self, state, runtime) -> dict[str, Any]:
        start_time = time.time()

        return {
            "start_time": start_time,
            "model_calls": 0,
            "tool_requests": 0,
            "total_tokens": 0,
        }

    def after_model(self, state, runtime) -> dict[str, Any]:
        last = state["messages"][-1]
        usage = last.usage_metadata or {}

        return {
            "model_calls": state.get("model_calls", 0) + 1,
            "tool_requests": (
                state.get("tool_requests", 0) + len(last.tool_calls)
            ),
            "total_tokens": (
                state.get("total_tokens", 0)
                + usage.get("total_tokens", 0)
            ),
        }

    def after_agent(self, state, runtime) -> dict[str, Any]:
        end_time = time.time()
        start_time = state["start_time"]
        execution_time = end_time - start_time

        return {
            "end_time": end_time,
            "execution_time": execution_time,
        }
```

## 5. Create and Invoke the Agent

``` python
agent = create_agent(
    model=model,
    tools=[add, sub, mul],
    middleware=[MetricMiddleware()],
)

result = agent.invoke({
    "messages": [
        HumanMessage(content="Add 16 and 8 and multiply with 9")
    ]
})
```

## 6. Print the Results

``` python
print(result["messages"][-1].content)

print("Model calls:", result["model_calls"])
print("Tool requests:", result["tool_requests"])
print("Total tokens:", result["total_tokens"])
print("Start time:", result["start_time"])
print("End time:", result["end_time"])
print("Execution time:", result["execution_time"], "seconds")
```

## 7. Example Output

One observed run produced:

``` text
Final answer: 216

Model calls: 3
Tool requests: 2
Total tokens: 2001
Start time: 1796969706.6493149
End time: 1796969710.2738357
Execution time: 3.624520778656006 seconds
```

The exact token count and execution time will vary between runs and
providers.

## 8. Important Concepts Learned

### A. Middleware inheritance

``` python
class MetricMiddleware(AgentMiddleware[MetricState]):
```

The custom middleware inherits from LangChain's `AgentMiddleware` and
specifies the custom state type.

### B. State schema

``` python
state_schema = MetricState
```

This associates the middleware with the custom state schema.

### C. State updates

Node-style middleware hooks return dictionaries containing state
updates.

``` python
return {
    "model_calls": state.get("model_calls", 0) + 1
}
```

The framework applies returned updates to the agent state. Fields not
included in the returned dictionary remain unchanged.

### D. Counting model calls

``` python
state.get("model_calls", 0) + 1
```

Read the existing count, default to zero if the key is absent, and
increment it by one.

### E. Counting tool requests

``` python
len(last.tool_calls)
```

Counts the tool calls requested in the latest model response. This
measures requests, not necessarily successful tool executions.

### F. Accumulating token usage

``` python
usage = last.usage_metadata or {}
```

Read usage metadata from the latest model response. If usage metadata is
unavailable, use an empty dictionary.

``` python
usage.get("total_tokens", 0)
```

Read the latest response's token count, defaulting to zero when the key
is unavailable.

Token reporting depends on the model provider and whether it supplies
usage metadata.

### G. Measuring execution time

``` python
execution_time = end_time - start_time
```

`before_agent()` records the starting timestamp. `after_agent()` records
the ending timestamp. Subtracting the two gives elapsed agent execution
time in seconds.

## 9. `after_model()` vs `after_agent()`

-   `after_model()` runs after each model response. It is suitable for
    tracking model calls, tool requests, and response token usage.
-   `after_agent()` runs after the agent finishes. It is suitable for
    measuring overall agent execution duration.

If an agent makes three model calls, `after_model()` runs three times,
while `before_agent()` and `after_agent()` each run once for that agent
invocation.

## 10. Possible Improvements

-   Track actual tool executions separately from tool requests.
-   Handle missing or provider-specific token usage explicitly.
-   Use `time.perf_counter()` for measuring elapsed duration when
    high-resolution timing is desired.
-   Add error handling so failed agent runs can also be measured.
-   Record metrics across multiple invocations for comparison.

## Key Takeaway

The central middleware pattern is:

**Read the current state → Perform custom logic → Return a dictionary of
state updates.**

This project connects the state-update pattern learned in LangGraph with
class-based lifecycle hooks in LangChain middleware.
