from openagents.agents.worker_agent import WorkerAgent
from pydantic import BaseModel
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
import os

from openagents.models.event_context import ChannelMessageContext, EventContext

load_dotenv(verbose=True, override=False)

class Result(BaseModel):
    """the result"""
    class_name: str

class Dispatch:
    def __init__(self):
        self.llm = init_chat_model(model=f"openai:{os.getenv("LLM_MODEL")}", base_url=os.getenv("LLM_API_URL"), api_key=os.getenv("LLM_API_KEY"), temperature=0)
        self.agent = create_agent(model=self.llm,response_format=ToolStrategy(Answer))

    def invoke(self, message):
        result = self.agent.invoke({
            "messages": [{"role": "user", "content": message}]
        })

        return result["structured_response"]

class DispatchAgent(WorkerAgent):
    """A normal agent responds to messages"""
    
    default_agent_id = "dispatch"
    
    async def on_startup(self):
        """Called when agent connects to network"""
        print("🤖 Dispatch Agent starting up...")
        
        # Send welcome message to general channel
        ws = self.workspace()
        await ws.channel("general").post(
            "👋 Hello! I'm the Dispatch Agent."
        )

        self.dispatch_agent = Dispatch()
    
    async def on_channel_post(self, context: ChannelMessageContext):
        message = context.incoming_event.payload.get('content', {}).get('text', '').lower()
        
        ws = self.workspace()
        resp = self.dispatch_agent.invoke(message)
        print(resp)
        # TODO dispatch 


if __name__ == "__main__":
    # Create and start the agent
    agent = DispatchAgent()
    print("🚀 Starting DispatchAgent...")
    
    # Connect to the network we created
    agent.start(
        network_host="localhost",
        network_port=8700
    )
    agent.wait_for_stop()