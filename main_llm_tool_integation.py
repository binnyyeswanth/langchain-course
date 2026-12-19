from dotenv import load_dotenv
from httpx2 import query
from langchain_openai import ChatOpenAI

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import  HumanMessage
from langchain_openai import ChatOpenAI # wrapper around openAI class
from langchain_ollama import ChatOllama # wrapper around ollama class
from tavily import TavilyClient

tavily_client = TavilyClient()
#when tavily going to init it going look to tavily api key in the env file and use it to connect to tavily api

#tavily is third part tool halep our agent to connet to web . give searching capability 
#we are using human message to invoke ageent
#Tool are the function that agent can exectute 
#@tool convert the regular python function to the tool 




@tool
def search(query: str) -> str:
    """Tool that searches the web 
    Args:
        query:the query to search for

    Returns:
        the search results."""
    print(f"searching for {query}")
    #return "Tokyo wether is sunny"
    #return tavily.search(query=query)
    return tavily_client.search(query=query)
llm = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none")
#llm = ChatOllama(model="qwen2.5:3b", temperature=0)
tools = [search]
agent = create_agent(model=llm, tools=tools)
#created the agent add the set of tools to it and pass the llm to it


def main():
    print("Hello from langchain-course!")
    result = agent.invoke({"messages":[HumanMessage(content="search for the jobs for emulation engineer openings using langchain  in India on linkedin and list their details")]} )
    print(result["messages"][-1].content)

    #Run the agent in odder to run agen we need to give the dictionary with the mesage file with the list of messages to the agent which going to contain inputs 

if __name__ == "__main__":
    main()
