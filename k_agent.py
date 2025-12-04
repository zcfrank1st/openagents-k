import re
from openagents.agents.worker_agent import WorkerAgent
from omini_rag import OminiRag
from dotenv import load_dotenv
from openagents.models.event_context import ChannelMessageContext, EventContext



load_dotenv(dotenv_path=".env", override=False)

class KAgent(WorkerAgent):
    default_agent_id = "k-agent"

    default_channels = ["#general"]
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)    
        self.rag = OminiRag()

        self.images = []

    async def on_startup(self):
        ws = self.workspace()
        await ws.channel("general").post("Hello from KAgent! Use '/k ' to communicate with me!")
    
    async def on_channel_post(self, context: ChannelMessageContext):
        print(context)
        message = context.incoming_event.payload.get('content', {}).get('text', '').lower()
        if any(word in message for word in ['/k']):
            ...
            # TODO 
            
    async def on_direct(self, context: EventContext):
        self.images = []

        # Try to get cache_id from context.event_threads
        cache_id = None
        shared_cache_thread = context.event_threads.get('thread:shared_cache.notification')
        if shared_cache_thread:
            for event in shared_cache_thread.events:
                if event.event_name == 'shared_cache.notification.created':
                    cache_id = event.payload.get('cache_id')
                    break
        
        if cache_id:
            message_text = context.incoming_event.payload.get('content', {}).get('text', '')
            # Pattern: 📎 filename - ...
            match = re.search(r"📎\s*(.*?)\s+-", message_text)
            if match:
                filename = match.group(1)
                print(f"Extracted filename from text: {filename}")
            self.images.append(f"{cache_id}_{filename}")
        
            try:
                multimodal_result = await self.rag.multi_query_rag(
                    img_path_list=self.images,
                    query="综合分析这些k线图",
                    mode="hybrid",
                )
                
                ws = self.workspace()
                await ws.agent(context.incoming_event.source_id).send(multimodal_result)
                
            except Exception as e:
                ws = self.workspace()
                await ws.agent(context.incoming_event.source_id).send(
                    f"I apologize, but I encountered an error: {str(e)}"
                )

if __name__ == "__main__":
    agent = KAgent()
    agent.start(
        network_host="localhost",
        network_port=8700,
        network_id="main"
    )
    agent.wait_for_stop()