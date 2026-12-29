
import os # handel env varible 
from typing import Any, Dict # typings for function declartaions

from dotenv import load_dotenv # load env 
from langchain.agents import create_agent 
from langchain.chat_models import init_chat_model # Use to initialze a chat clinet to make llm request 
#which is going to recive a string and going to retrun as the coorect chat model
from langchain.messages import ToolMessage
#We retreving the entore retrival pile with a n agent which is going to have a retrva tool 
#So it going to retrive the relevent context the document tahe retrival is going to be markerd as tool messaeg 
# Tool message is going to be type of messahe that is containg a tool execution , in our case it going to be retrival tool 
from langchain.tools import tool
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings
#we want to embed the query and trun it into a vector befor we ge the rlevent context 

load_dotenv()

# Initialize embeddings (same as ingestion.py)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

#Initialize vector store
#Intiniling the emabbeding models 
#Its will knoe How to embed the text and work with Embedding 
vectorstore = PineconeVectorStore(
    index_name="langchain-docs", embedding=embeddings
)
# Initialize chat model
model = init_chat_model("gpt-6.2-sol", model_provider="openai")

#Its going to recive the query ,This qury is to be the user Query 
#Content_and_artifact mena s it going to retrun two values
#Content means it going to retrun one value 
@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve relevant documentation to help answer user queries about LangChain."""
    # Retrieve top 4 most similar documents
    retrieved_docs = vectorstore.as_retriever().invoke(query, k=4)
    # (vectorstore.as_retriever())  this hole thing is a retrevier for this invoke is going to perform similarity search
    #For similarty search we provide the query. quest string that we want to embed and find the relevt document
    #k=4 no of doc we went to get the most 
    # retrived_doc get the list of doc we add to our prmpt 
    # Serialize documents for the model
    serialized = "\n\n".join(
        (f"Source: {doc.metadata.get('source', 'Unknown')}\n\nContent: {doc.page_content}")
        for doc in retrieved_docs
    )
    #the serilaze context that we are going to pass to the LLM 
    
    # Return both serialized content and raw documents
    return serialized, retrieved_docs

#Agent that going to use this the above tool 
def run_llm(query: str) -> Dict[str, Any]:
    """
    Run the RAG pipeline to answer a query using retrieved documentation.
    
    Args:
        query: The user's question
        
    Returns:
        Dictionary containing:
            - answer: The generated answer
            - context: List of retrieved documents
    """
    # Create the agent with retrieval tool
    system_prompt = (
        "You are a helpful AI assistant that answers questions about LangChain documentation. "
        "You have access to a tool that retrieves relevant documentation. "
        "Use the tool to find relevant information before answering questions. "
        "Always cite the sources you use in your answers. "
        "If you cannot find the answer in the retrieved documentation, say so."
    )
    
    agent = create_agent(model, tools=[retrieve_context], system_prompt=system_prompt)
    
    # Build messages list
    #Prepares the user’s question as a chat message.
    messages = [{"role": "user", "content": query}]
    
    # Invoke the agent
    ##Sends that message to the agent and waits for its response. The agent may use its configured instructions or tools.
    response = agent.invoke({"messages": messages})
    
    # Extract the answer from the last AI message
    #Gets the last message in the response (usually the agent’s reply) and saves its text in answer
    answer = response["messages"][-1].text
    
    # Extract context documents from ToolMessage artifacts
    context_docs = []
    for message in response["messages"]:
        # Check if this is a ToolMessage with artifact
        if isinstance(message, ToolMessage) and hasattr(message, "artifact"):
            # The artifact should contain the list of Document objects
            if isinstance(message.artifact, list):
                context_docs.extend(message.artifact)
    
    return {
        "answer": answer,
        "context": context_docs
    }

if __name__ == '__main__':
    result = run_llm(query="what are deep agents?")
    print(result)