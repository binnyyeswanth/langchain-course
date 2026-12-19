from dotenv import load_dotenv
from httpx2 import query
from langchain_openai import ChatOpenAI

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import  HumanMessage
from langchain_openai import ChatOpenAI # wrapper around openAI class
from langchain_ollama import ChatOllama # wrapper around ollama class
from langchain_tavily import TavilySearch


llm = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none")
#llm = ChatOllama(model="qwen2.5:3b", temperature=0)
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools)
#created the agent add the set of tools to it and pass the llm to it


def main():
    print("Hello from langchain-course!")
    result = agent.invoke({"messages":[HumanMessage(content="search for the jobs for emulation engineer openings using langchain  in India on linkedin and list their details")]} )
    print(result["messages"][-1].content)

    #Run the agent in odder to run agen we need to give the dictionary with the mesage file with the list of messages to the agent which going to contain inputs 

if __name__ == "__main__":
    main()
