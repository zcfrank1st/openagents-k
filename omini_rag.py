import os

from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc, logger
from raganything import RAGAnything, RAGAnythingConfig
from omini_log import configure_logging
import asyncio  

class OminiRag:
    def __init__(self):
        config = RAGAnythingConfig(
            working_dir=os.getenv("WORKING_DIR"),
            parser="mineru",  # Parser selection: mineru or docling
            parse_method="auto",  # Parse method: auto, ocr, or txt
            enable_image_processing=True,
            enable_table_processing=True,
            enable_equation_processing=True,
            parser_output_dir=os.getenv("OUTPUT_DIR"),
        )

        def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
            return openai_complete_if_cache(
                os.getenv("LLM_MODEL"),
                prompt,
                system_prompt=system_prompt,
                history_messages=history_messages,
                api_key=os.getenv("LLM_API_KEY"),
                base_url=os.getenv("LLM_API_URL"),
                **kwargs,
            )

        # Define vision model function for image processing
        def vision_model_func(
            prompt,
            system_prompt=None,
            history_messages=[],
            image_data=None,
            messages=None,
            **kwargs,
        ):
            # If messages format is provided (for multimodal VLM enhanced query), use it directly
            if messages:
                return openai_complete_if_cache(
                    os.getenv("VLM_MODEL"),
                    "",
                    system_prompt=None,
                    history_messages=[],
                    messages=messages,
                    api_key=os.getenv("VLM_API_KEY"),
                    base_url=os.getenv("VLM_API_URL"),
                    **kwargs,
                )
                    # Traditional single image format
            elif image_data:
                return openai_complete_if_cache(
                    os.getenv("VLM_MODEL"),
                    "",
                    system_prompt=None,
                    history_messages=[],
                    messages=[
                        {"role": "system", "content": system_prompt}
                        if system_prompt
                        else None,
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{image_data}"
                                    },
                                },
                            ],
                        }
                        if image_data
                        else {"role": "user", "content": prompt},
                    ],
                    api_key=os.getenv("VLM_API_KEY"),
                    base_url=os.getenv("VLM_API_URL"),
                    **kwargs,
                )
            else:
                return llm_model_func(prompt, system_prompt, history_messages, **kwargs)

        # Define embedding function - using environment variables for configuration
        embedding_dim = int(os.getenv("EMBEDDING_DIM", "3072"))
        embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")

        embedding_func = EmbeddingFunc(
            embedding_dim=embedding_dim,
            max_token_size=8192,
            func=lambda texts: openai_embed(
                texts,
                model=embedding_model,
                api_key=os.getenv("EMBEDDING_API_KEY"),
                base_url=os.getenv("EMBEDDING_API_URL"),
            ),
        )

        # Initialize RAGAnything with new dataclass structure
        self.rag = RAGAnything(
            config=config,
            llm_model_func=llm_model_func,
            vision_model_func=vision_model_func,
            embedding_func=embedding_func,
        )

    async def process_with_rag(
        self,
        folder_path: str,
        output_dir: str,
    ):
        try:
            original_parse = self.rag.parse_document  
      
            async def wrapped_parse(file_path, output_dir, parse_method, display_stats, **kwargs):  
                # 强制添加backend参数  
                kwargs['backend'] = 'vlm-http-client'  
                kwargs['vlm_url'] = os.getenv("MINERU_URL") 
                # kwargs['lang'] = 'ch'  
                # kwargs['device'] = 'cuda:0'  
                return await original_parse(file_path, output_dir, parse_method, display_stats, **kwargs)  
            
            # 替换方法  
            self.rag.parse_document = wrapped_parse  
      
            # 现在可以使用process_folder_complete,它会使用修改后的parse_document  
            await self.rag.process_folder_complete(  
                folder_path=folder_path,
                output_dir=output_dir,
                max_workers=int(os.getenv("MAX_WORKERS", "4")),  # 全流程并行  
                recursive=False  
            )  
            # await self.rag.process_documents_with_rag_batch(
            #     file_paths=[folder_path],
            #     output_dir=output_dir,
            #     max_workers=int(os.getenv("MAX_WORKERS", "4")),  # 设置并发worker数量  
            #     recursive=False,
            #     backend="vlm-http-client", 
            #     vlm_url=os.getenv("MINERU_URL")
            # )
            logger.info(f"Document processed successfully: {folder_path}")
        except Exception as e:
            logger.error(f"Error processing with RAG: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())

    async def multi_query_rag(
        self,
        img_path_list: list,
        query="分析这张图片的内容",
        mode="hybrid",
    ):
        logger.info(
            "\n[Multimodal Query]: Analyzing performance data in context of document"
        )
        multimodal_result = await self.rag.aquery_with_multimodal(      
            query,  
            multimodal_content=[{  
                "type": "image",  
                "img_path": img_path,
            } for img_path in img_path_list],  
            mode=mode  
        )
        logger.info(f"Answer: {multimodal_result}")
        return multimodal_result

    async def query_rag(
        self,
        query,
        mode="hybrid",
    ):
        logger.info(
            "\n[Multimodal Query]: Analyzing performance data in context of document"
        )
        result = await self.rag.aquery(      
            query,  
            mode=mode  
        )
        logger.info(f"Answer: {result}")
        return result


async def main():
    """Main async function to process all PDF files"""
    # Configure logging first
    configure_logging()

    print("Omini Rag")
    print("=" * 30)
    print("Processing document with multimodal RAG pipeline")
    print("=" * 30)

    omini_rag = OminiRag()

    await omini_rag.process_with_rag(
        folder_path="doc",
        output_dir="output",
    )

if __name__ == "__main__":
    asyncio.run(main())
