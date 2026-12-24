from dotenv import load_dotenv
load_dotenv()
from langchain.chat_models import init_chat_model #In it cat models Help in initializing the LangChain chat models with the string 
from langchain.tools import tool #Take that cosutume functions and convert into the tools 
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langsmith import traceable
#ToolMessage conatinging the tool results
#ystem message gives the AI instructions about how to behave or context for the conversatio  .
#  HumanMessage represents user input or queries, 
# while AIMessage represents the model's responses. These message types facilitate structured communication between the user and the AI model.

MAX_ITERATION = 10
MODEL_NAME = "gpt-4o"

#-- Toold (LangChain @taool decorator) --#
@tool
def get_product_price(product: str) -> float:
    """Look up a catalog price. Supported products: laptop, headphones, keyboard.
    Use the product name as listed; no brand or model is needed."""
    print(f">> Executing get_product_price with product: {product}")    
    prices = {
        "laptop": 1299.99,
        "headphones": 149.95,
        "keyboard": 89.50,
    }
    return prices.get(product,0) #dictionary.get(key, default)

@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier  to a price and return the final price 
    Available tiers: bronze, silver, gold"""
    print(f">> Executing apply_discount with price: {price} and discount_tier: {discount_tier}")
    discount_percentages = {
        "bronze": 5,
        "silver": 12,
        "gold": 23,
    }
    discount=discount_percentages.get(discount_tier, 0)

    return round(price * (1 - discount / 100),2) # round it to decimals

#when we use the @tool decatoator it going to take all the information about the function that is function name , whar arguments it recive and what is the return value , docstring and it going to format it accordimgly to the model providers requirment
# convert it into a tool that can be used by the agent. The function signature defines the input parameters and their types, while the docstring provides a description of what the function does. This information is crucial for the agent to understand how to use the tool effectivel 
# type we are passing to function and description inside the tool is very important because those are the ones passed  to llms

@traceable(name="LangChian Agent Loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount] ## created all the tool in a list 
    tools_dict = {}
    for t in tools:
        tools_dict[t.name] = t
    print (tools_dict)
    llm = init_chat_model(model=MODEL_NAME, temperature=0)
    llm_with_tools = llm.bind_tools(tools) 
    #To know LLM about the tools we have created we need to wrap the llm with the tools
    #Your program sends the LLM the user’s question and descriptions of the available tools—their names, purposes, and arguments.
    #If the LLM decides a tool is needed, it replies with a tool call, naming the tool and providing its arguments. For example: “Call get_product_price with product="laptop".”
    #Your program looks up and runs that tool, then sends the result back to the LLM.
    print(f">> Running agent loop with question: {question}")
    print("="*60)
    #implemeting the brin of the agent sending bunch of prompts that i am sending to the llm 
    #which is going to levarage these reasoning capabilits and use it as a reasong agent to deicde what is the answer or if we need to excete a tool or not 
    
    #list mesage sending to llm 
    messages = [SystemMessage(content="You are a helpful  shopping assistant that ."
                            "you have access to  about product catalog tool"
                            "and a discount tool. \n\n "
                            "STRICT RULES - you must follow these exactly:\n"
                            "1.NEVER guess or assume any product price"
                            "You MUST call get_product_price firt to get the real price \n"
                            "2.Only call apply_discount After you have recived"
                            "a price from the get_product_price. pass the exact price"
                            "3.Never calculate discount yourself using math."
                            "Always use the apply_discount tool.\n"
                            "4.IF the user does not specify a discount tier"
                            "ask them which tier to use -do not assume one"
                            ),HumanMessage(content=question)]
   
    #-- Langchain agent loop --#
    # On each iteration, send the conversation messages to the LLM.
    # If the LLM decides a tool is needed, execute it and send the result back.
    # Repeat until the LLM returns a final answer.
    for iteration in range(1, MAX_ITERATION + 1):
        print(f"\n ---Iterations: {iteration}")
        # The AI message may contain tool calls or the final answer.
        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls
        # If there are no tool calls, this is the final answer.
        if not tool_calls:
            print(f">> Final answer: {ai_message.content}")
            return ai_message.content

        #process only the first tool call for simplicity
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args")
        tool_call_id = tool_call.get("id")

        print(f">> Tool call: {tool_name} with arguments: {tool_args}")
        #tool_to_use is a python lang chain tool which we can invoke. which we can use the invoke method 
        tool_to_use = tools_dict.get(tool_name)

        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found")
        
        observation = tool_to_use.invoke(tool_args)
        #result = object.invoke(input)
        #.invoke() is a method that tells a LangChain model, chain, or tool to run once with the given input. It waits for the run to finish and returns the result.
        #invoke the tool

        print(f"[Tool result] {observation}")
        # Keep a conversation history across iterations.
        # Append the assistant's tool-call message and the tool's result to `messages`.
        # Send the updated history to the LLM so it can use previous tool results
        # when deciding what to do next.

        messages.append(ai_message)
        messages.append(ToolMessage(content=str(observation), tool_call_id=tool_call_id))
        #Appending the Mesage with the ai_message which going to containg the tool call so to get the dession of the LLM to get the prudct prize 
        # Also append to the messahe the tool reults so this is going to the Observation that we had   tool_call_id for the tracing 

    print("ERROR:Max iteration reached without a final answer")
    return None
if __name__ == "__main__":
    print("Hello from langchain-course!")
    print()
    result = run_agent("What is the price of a laptop after applying  gold discount?")
    