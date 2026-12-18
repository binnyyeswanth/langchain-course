import os  # to read the envs

from dotenv import load_dotenv
import langchain_core
from langchain_core.prompts import PromptTemplate #import tempalte class
from langchain_openai import ChatOpenAI # wrapper around openAI class
from langchain_ollama import ChatOllama # wrapper around ollama class

load_dotenv()  # load all env form .env from the file


def main():
    print("Hello from langchain-course!")
    information = """Elon Reeve Musk (/ˈiːlɒn/ ⓘ EE-lon; born June 28, 1971) is an industrialist. He is the chief executive officer (CEO) and largest shareholder of Tesla and SpaceX and has been the wealthiest person in the world since 2025, briefly becoming the only trillionaire (in terms of US dollars) in June 2026; as of December 2026, Forbes estimates his net worth to be $919 billion.

Born into the wealthy Musk family in Pretoria, South Africa, Musk emigrated to Canada in 1989; he has Canadian citizenship as his mother Maye was born there. He received bachelor's degrees in 1997 from the University of Pennsylvania before moving to California, United States, to pursue business ventures. In 1995, he co-founded Zip2, a web software company. Following its sale in 1999, he co-founded X.com, an e-commerce payment system that merged with Confinity in March 2000 to form PayPal"""

    summary_template = """
give the information {information} about the person i want to create :
1 . Ashort summary
2. Two intreseting facts about them 
"""

    summary_prompt_template = PromptTemplate(
        input_variables=["information"],
        template=summary_template
    )

    #input_varible what we are filling at the runtime that is information
    #template=summary_template passes that text into PromptTemplate.
    #input_variables=["information"] tells LangChain that {information} is a placeholder inside the template.

    #llm = ChatOpenAI(model_name="gpt-3.5-turbo",temperature=0)
    llm = ChatOllama(model="gemma3:270m", temperature=0)


    chain = summary_prompt_template | llm  
    # pipe the prompt template to the llm
    # send our prompt to the llm and get the response
    response = chain.invoke({"information": information}) 
    #invoke the inkove method of the summary_prompt_template and pass the information variable to it. The response will be a dictionary with the key "text" containing the generated summary.
    #text = "My paragraph about Elon Musk"
    #response = chain.invoke({"information": text})
    print(response.content)  # print the response from the llm


if __name__ == "__main__":
    main()
