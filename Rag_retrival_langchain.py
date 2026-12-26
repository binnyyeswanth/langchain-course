import os
from dotenv import load_dotenv
#from langchain_community.document_loaders import TestLoader #to load documant 
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
# its a runnable that is going to let its input passthrogh when it invoked , it has the ability to be confrigure such that we additionally key to the output 
# if the input is a dictinoary
from operator import itemgetter
# iteam  getter it a python utility function from operator module that create the callable object to fect itea from an Object using indexing 
from langchain_core.prompts import ChatPromptTemplate
#chatPromt temapate this what form going form rag prompt
from langchain_core.messages import HumanMessage
# this whatt going to invoking the pipe line 
from langchain_openai import ChatOpenAI,OpenAIEmbeddings
#chatOpenAI for llm mode
#OpenAI Emdedding for our embedding models 
from langchain_pinecone import PineconeVectorStore

load_dotenv()
print("Initializing compoenets....")

embeddings = OpenAIEmbeddings()
llm = ChatOpenAI(model="gpt-4o-mini")
vectorstore = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"],embedding=embeddings
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
#we want use this vector stor and use searching capabilitys so we want to make similary searches to find the relavent context in the RAG pipe line
#Vectorstore has the method called retriver it going to return us the object vectorstoreretriver
# vectorstoreretriver going to give us the vector store  searching capabilitys
#search_k means every thime we search on vector store and get the relevent chunks , limiting to 3 tha tare top 3

prompt_template = ChatPromptTemplate.from_template(
    """Answer the Question based only on the following context:
    {context}
    
    Question:{question}
    provide a detailed answer
    """,
)
#context is over argumational part , question is our original prompt 

def format_docs(docs):
    """Format retrived documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)
#docs are the lang chai documets 
#this sfunctiom take the documents retrive form the data store and simple going to formate them nicely into a string 
#itterate over the docs and every doc have the page_contect which is the string and simple appending the new lines 
#if we have bunch of documants we are simply going to format them as one string one string going to be our context 

#======================================================
# implemeting ragretrival with out using the langchain
#======================================================
def retrieval_chain_without_lcel(query:str):
    """
    Simple retrival Chain without LCEL
    Manually retrives documnets, formats the, and generates a responce 
    
    Limitations:
    -Manual step by step execution
    -No Built in streamin support
    -No async support with =out additional code
    -Harder to compose with other chains
    -more verbose and error pron


    """
    #the most relevent document , retrevier is the lang chai runannable 
    #A Runnable is just a LangChain part you can give input to and get a result from—like a retriever, prompt, or AI model. chain = prompt_template | llm
    #You can connect parts with |:
    #That means “send the input to the prompt, then send the prompt’s result to the model.” Run the whole chain with:
    #chain.invoke(input)
    #vector storage reterval ha sthe invoe method . it going to run get_relevent documant take our qurty 
    # and retrun us a list of doucuments which are most releven t documents 

    #step 1: Retrive relevenat documants
    docs = retriever.invoke(query) #retrun us  most releven  documents from our qury 

    #step2 :: Format documaent into context string
    context =  format_docs(docs)

    #Steps3 : Format the prompt with context and question 
    messages = prompt_template.format_messages(context=context, question=query)
    # going to give the list of messages holding one messages which is every ting we want to send to the llm

    #Steps 4 : Invoke LLM with the formatted messages
    response = llm.invoke(messages)

    #Steps 5 : Return the contect
    return response.content

#===============================================
#Implementation : with LECEL (LnagCahian Expression Language)
#===============================================
# this function doec not recive any agruments , Resaon for this is that this function is going to eventually retrun us a LangChain
# So the Chain is going to be a LangChain runnable . so we can go and use invoke method and what the function will return , In the input to the chian is going to be the input to teh invoke function 
def create_retrieval_chain_with_lcel():

    """Create a retrieval chain using LCEL (LangChain Expression Language).
    Returns a chain that can be invoked with {"question": "..."}

    Advantages over non-LCEL approach:
    - Declarative and composable: Easy to chain operations with pipe operator (|)
    - Built-in streaming: chain.stream() works out of the box
    - Built-in async: chain.ainvoke() and chain.astream() available
    - Batch processing: chain.batch() for multiple inputs
    - Type safety: Better integration with LangChain's type system
    - Less code: More concise and readable
    - Reusable: Chain can be saved, shared, and composed with other chains
    - Better debugging: LangChain provides better observability tools
    """
    retrieval_chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | RunnableLambda(format_docs)
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )
     #prompet templet of the RAG prompt that we warote with the user question set this to LLM as the input 
     #giving the LLm resopce to the SDR output pasr simply to acces the .contect of the responce 
     # we want some how invok ethe retriver then to pipe the resukt of the retriver to the format document function
     # And that to pipe to the prompt templet , envatullay format documents retrun us a string thi si going to piped to prompt templet 
     #format_docs is a regular Python function: it takes documents and joins their text together Wrapping it like this: RunnableLambda(format_docs)
     # Now LCEL can connect it to other steps with | and run it as part of a chain.
     #prompt templet it need to recieve the question of the user  and context which is the string 
     #fromt_docs out not going to do for us the above Assigned to the key context” means put the result into a dictionary entry named "context".
     #so the result is going to be under the context key when we inkoe the prmpt templet 
     #Runnable pass throgh create a new dictinoey that is going to combine the original input with the nre computed filed that we explicty mentioned 
     #we are using Runnable pass throgh input not going to chnage , output stll have the dictonary of the question what is the pinecone 
     #iteamgetter is equvalent to lamdba x:x["question"]

     
    #RunanablePassthrogh.assign(context=itemgetterstrg | retriver | format_docs) | promt_templet | llm | StrOutputPaser())
    #Input for is a dictonary with the key of the question and its going to have some value so this going to be the input when we invoke now this chain and this is the first part of the chain . 
    #so the first step is wrapped entirly with a runabble pass throgh so this means we dont chnage the input so the result of invoking thisis still going to have as disctionary with key of questions and its going to have thsi value inside it . 
    # because we use the assignementhod and we gave it keyword argument of context so this menas we are adding now to this output dictionary another key is going to be context and value of the key is going to be the chain running over hear we are still inside a runnable pass throgh . 
    # so this means that the input for running this chain sun cghain is going to be original input . out of this runnablepass thright is going to be as dictinoary with key of question and key of context after retriving , asnd send to prompt templet

    #AI GERATED ===================================
    #1)You invoke it with a dictionary, for example: {"question": "What is Pinecone?"}.
    #2)RunnablePassthrough keeps that original dictionary.
    #3)assign(context=...) calculates a new value for "context":
        #itemgetter("question") takes out the question.
        #retriever searches for relevant documents.
        #format_docs joins those documents into text.
    #4)assign adds that text to the original dictionary. It now looks like:
        #{
        #"question": "What is Pinecone?",
        #"context": "Pinecone stores and searches vectors."
        #}
    #5)The prompt template uses both values to make a prompt.
    #6)The LLM answers, and StrOutputParser returns the answer as plain text.
    #So, the input question is preserved; the chain adds the retrieved text as "context" before sending both to the prompt
    return retrieval_chain



if __name__ == "__main__":
    print("Retriveing...")

    query = "what is Pinecone in machine learing"

     # ========================================================================
    # Option 2: Use implementation WITH LCEL (Better Approach)
    # ========================================================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 2: With LCEL - Better Approach")
    print("=" * 70)
    print("Why LCEL is better:")
    print("- More concise and declarative")
    print("- Built-in streaming: chain.stream()")
    print("- Built-in async: chain.ainvoke()")
    print("- Easy to compose with other chains")
    print("- Better for production use")
    print("=" * 70)

    chain_with_lcel = create_retrieval_chain_with_lcel() # this going to retrive us witha langchain chain which is a runannable . so it heva invoke method 
    result_with_lcel = chain_with_lcel.invoke({"question": query}) # we can invoke it with the input of the dictnoary 
    print("\nAnswer:")
    print(result_with_lcel)