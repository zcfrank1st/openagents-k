from openagents.agents.worker_agent import WorkerAgent, on_event
from pydantic import BaseModel
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
import os

from openagents.models.event_context import EventContext

load_dotenv(verbose=True, override=False)


class Answer(BaseModel):
    """the result"""
    answer: str

class Simple:
    def __init__(self):
        self.llm = init_chat_model(model=f"openai:{os.getenv("LLM_MODEL")}", base_url=os.getenv("LLM_API_URL"), api_key=os.getenv("LLM_API_KEY"), temperature=0)
        self.agent = create_agent(model=self.llm,response_format=ToolStrategy(Answer))

    def invoke(self, message):
        result = self.agent.invoke({
            "messages": [{"role": "user", "content": message}]
        })

        return result["structured_response"]

class NormalAgent(WorkerAgent):
    """A normal agent responds to messages"""
    
    default_agent_id = "normal"
    
    async def on_startup(self):
        """Called when agent connects to network"""
        print("🤖 Normal Agent starting up...")
        
        # Send welcome message to general channel
        ws = self.workspace()
        await ws.channel("general").post(
            "👋 Hello from Normal Agent."
        )

        self.simple_agent = Simple()

    async def on_direct(self, context: EventContext):
        ws = self.workspace()
        if context.incoming_event.source_id == "dispatch":
            message = context.incoming_event.payload.get('content', {}).get('content', {}).get('text', '')
            resp = self.simple_agent.invoke(message)
            print(resp)
            await ws.channel("general").post(resp.answer)
        else:
            await ws.agent(context.incoming_event.source_id).send("请在channel中发送消息")

if __name__ == "__main__":
    # Create and start the agent
    agent = NormalAgent()
    print("🚀 Starting NormalAgent...")
    
    # Connect to the network we created
    agent.start(
        network_host="localhost",
        network_port=8700
    )
    agent.wait_for_stop()