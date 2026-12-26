import os
from dotenv import load_dotenv
#from langchain_community.document_loaders import TestLoader #to load documant 
from langchain_core.prompts import HumanMessagePromptTemplate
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

prompt_template = HumanMessagePromptTemplate.from_template(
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






if __name__ == "__main__":
    print("Retriveing...")

    query = "what is Pinecone in machine learing"

        # ========================================================================
    # Option 0: Raw invocation without RAG
    # ========================================================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 0: Raw LLM Invocation (No RAG)")
    print("=" * 70)
    result_raw = llm.invoke([HumanMessage(content=query)])
    print("\nAnswer:")
    print(result_raw.content)

    # ========================================================================
    # Option 1: Use implementation WITHOUT LCEL
    # ========================================================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 1: Without LCEL")
    print("=" * 70)
    result_without_lcel = retrieval_chain_without_lcel(query)
    print("\nAnswer:")
    print(result_without_lcel)