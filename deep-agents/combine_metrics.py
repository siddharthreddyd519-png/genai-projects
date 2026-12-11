import os
import time
from typing import Any,TypedDict
from typing_extensions import NotRequired
from langchain.agents import create_agent,AgentState
from langchain.agents.middleware import AgentMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage,HumanMessage,ToolMessage,AIMessage
from dotenv import load_dotenv
load_dotenv()
model_name=os.getenv("MODEL_NAME")
model=init_chat_model(model_name)
@tool
def add(a:int,b:int)->int:
    '''add a and b'''
    return a+b
@tool
def sub(a:int,b:int)->int:
    '''subtract b from a'''
    return a-b
@tool
def mul(a:int,b:int)->int:
    '''mul a and b'''
    return a*b
class MetricState(AgentState):
    model_calls:NotRequired[int]
    tool_requests:NotRequired[int]
    total_tokens:NotRequired[int] 
    start_time:NotRequired[float]
    end_time:NotRequired[float]
    exe_time:NotRequired[float]
class MetricMiddleware(AgentMiddleware):
    state_schema=MetricState
    def before_agent(self, state, runtime)->dict[str,Any]:
        start_time=time.time()
        return {
            "start_time":start_time,
            "model_calls":0,
            "tool_requests":0,
            "total_tokens":0
        }
    
    def after_model(self, state, runtime):
        last=state["messages"][-1]
        usage=last.usage_metadata or {}
        return {
             "model_calls":state.get("model_calls",0)+1,
             "tool_requests": state.get("tool_requests", 0) + len(last.tool_calls),
             "total_tokens": state.get("total_tokens", 0) + usage.get("total_tokens", 0)
        }
    def after_agent(self, state, runtime):
        end_time=time.time()
        start_time=state["start_time"]
        exe_time=end_time-start_time
        return {
            "end_time":end_time,
            "exe_time":exe_time
        }
agent=create_agent(
    model=model,
    tools=[add,sub,mul],
    middleware=[MetricMiddleware()]
)
result=agent.invoke({
    "messages":[HumanMessage(content="add 16 and 8 and multiply with 9")]
}
)
print(result["messages"][-1].text)
print(result["start_time"])
print(result["model_calls"])
print(result["tool_requests"])
print(result["total_tokens"])
print(result["end_time"])
print(result["exe_time"])

