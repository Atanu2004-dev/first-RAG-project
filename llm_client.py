from functools import lru_cache
from langchain_google_genai import ChatGoogleGenerativeAI,GoogleGenerativeAIEmbeddings
import config 

@lru_cache(maxsize=1)
def get_chat_model() -> ChatGoogleGenerativeAI:
    """
    Create (or reuse) the Gemini chat model used for every LLM call.

    The chat model does two jobs in this project: writing alternative versions
    of the user's question, and writing the final answer from the retrieved
    context.

    Returns:
        A configured LangChain ChatGoogleGenerativeAI model.

    Raises:
        ValueError: If GEMINI_API_KEY is missing.
    """    
    config.check_gemini_key()

    return ChatGoogleGenerativeAI(
        model =config.GEMINI_CHAT_MODEL,
        temperature=config.LLM_TEMPERATURE,
        api_key=config.GEMINI_API_KEY,
    )

@lru_cache(maxsize=1)
def get_embedding_model() -> GoogleGenerativeAIEmbeddings:
    """
    Create (or reuse) the Gemini embedding model used to build the vector index.

    An embedding turns a piece of text into a list of numbers (a vector).
    Texts with similar meaning get similar vectors, which is what makes
    "search by meaning" possible.

    Returns:
        A configured LangChain GoogleGenerativeAIEmbeddings model.

    Raises:
        ValueError: If GEMINI_API_KEY is missing.
    """
    config.check_gemini_key()

    return GoogleGenerativeAIEmbeddings(
        model=config.GEMINI_EMBEDDING_MODEL,
        api_key=config.GEMINI_API_KEY,
    )