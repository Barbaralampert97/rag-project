from qdrant_client import QdrantClient # Conecta e gerencia o banco Qdrant
from langchain_openai import OpenAIEmbeddings, ChatOpenAI # Gera vetores a partir de textos e Gera respostas (LLM da OpenAI)
from langchain_qdrant import QdrantVectorStore # Integra a LangChain com o Qdrant
from dotenv import load_dotenv
import os



# 🔹 Carrega as variáveis do .env
load_dotenv()

class EmbeddingSelfQuery:
    def __init__(self):
        #  Cria uma instância do modelo da OpenAI (via LangChain):
        self.llm = ChatOpenAI(model = "gpt-4.1-mini", temperature=0)

        # Conecta ao banco vetorial Qdrant:
        self.client = QdrantClient(
            host = os.getenv('QDRANT_HOST'),
            port = int(os.getenv('QDRANT_PORT')),
            timeout= 120,
            
        )
        
        # guarda um modelo de embeddings, ou seja, um modelo usado para transformar textos em vetores numéricos
        self.model = OpenAIEmbeddings(
            model="text-embedding-3-small",
        )
        
        '''
        QdrantVectorStore é o “conector” entre o LangChain e o banco vetorial Qdrant
        '''
        def qdrant_vector_store(self, collection_name: str):
            return QdrantVectorStore(
                client=self.client,
                collection_name=collection_name,
                embeddings=self.model,
                sparse_vector_name="text-sparse",
                vector_name="text-dense",
            )