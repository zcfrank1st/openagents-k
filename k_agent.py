import re
from openagents.agents.worker_agent import WorkerAgent
from omini_rag import OminiRag
from dotenv import load_dotenv
from openagents.models.event_context import EventContext
from pathlib import Path


load_dotenv(dotenv_path=".env", override=False)

class KAgent(WorkerAgent):
    default_agent_id = "k"

    default_channels = ["#general"]
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)    
        self.rag = OminiRag()

        self.images = []

    async def on_startup(self):
        print("🤖 K Agent starting up...")

        ws = self.workspace()
        await ws.channel("general").post("👋 Hello from KAgent!")
            
    async def on_direct(self, context: EventContext):
        ws = self.workspace()
        print(context.model_dump_json())
        
        if context.incoming_event.source_id == "dispatch":
            content = context.incoming_event.payload.get("content", {}).get("content", {})
            # prompt = content.get("text", "")
            files = content.get("files", [])

            self.images = []
            for file in files:
                cache_id = file.get("file_id", "")
                filename = file.get("filename", "")
                if cache_id and filename:
                    self.images.append(f".\k_networks\mods\openagents.mods.core.shared_cache\shared_cache\files\{cache_id}_{filename}")
            
            try:
                multimodal_result = await self.rag.multi_query_rag(
                    img_path_list=self.images,
                    query="综合分析这些k线图",
                    mode="hybrid",
                )
                    
                ws = self.workspace()
                await ws.channel("general").post(multimodal_result)
                    
            except Exception as e:
                ws = self.workspace()
                await ws.channel("general").post(
                    f"I apologize, but I encountered an error: {str(e)}"
                )
        else:
            await ws.agent(context.incoming_event.source_id).send("请在channel中发送消息")

if __name__ == "__main__":
    agent = KAgent()
    agent.start(
        network_host="localhost",
        network_port=8700,
        network_id="main"
    )
    agent.wait_for_stop()