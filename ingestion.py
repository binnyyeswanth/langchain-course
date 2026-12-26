import os
from dotenv import load_dotenv
#from langchain_community.document_loaders import TestLoader #to load documant 
from langchain_unstructured import UnstructuredLoader # help us to load many types of unstructed text 
from langchain_text_splitters import CharacterTextSplitter  # allows us take lots of text which is large and split it into chunks
# chunck over lap specify the amount of overlap between teh chunks when we split into smaller parts , helps was chucks wont distrubs the context or the meaing 
#len determine the chuck size 
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore #vector database

load_dotenv()

if __name__ == '__main__':
    print("Ingesting...")
    loader = UnstructuredLoader(
        file_path="mediumblog1.txt",
        chunking_strategy="basic",
        max_characters=1000000)#max_char is big beacuse we want to laod entire file into one documat 
    document = loader.load() # this going to load the file into a langchain document

    print("splitting...")
    text_splitter = CharacterTextSplitter(chunk_size=1000,chunk_overlap=0)#chunk_size limit the chuck size to 1000 char , chuck_overlap=0 means no over lap over the chunks
    texts =text_splitter.split_documents(document)#Create teh chunks it need to inloe using method called split_doument  , slip_documant recive the list of documents 
    print(f"created {len(texts)} chunks")  

    embeddings = OpenAIEmbeddings(api_key=os.environ["OPENAI_API_KEY"])#OpenAIEmbedding object
    print("ingesting....")

    PineconeVectorStore.from_documents(
        documents=texts,
        embedding=embeddings,
        index_name=os.environ["INDEX_NAME"],
    )
    #Any langchain Vectorstore has from_documant .it sgoing to recive text which is list of documant , embedding oject has info embeddings model info we used 
    #index nave alavlibe in on env 

    #what langchain going to do it going to itterate all the documents and chucks and going to embedd each and every one of them and then it going to store it in the vector store  
    print("finish")  

    #1) Use langchain to laod our docemants with testloader
    # 2)  we slipts them into smaller chucks with testsplitter
    #3) Took the embedding models and lang chain help us embedded all of those chucks and store them into vector store this injection part to papulate our vector data base
    #4) until now is the fist part of the rag 
    #5) from hear is the secound part of the rag  called retrival
    #6)taking the user question emebbing it and trun it into the vector and use the vector store to find those relavent vectors  
    #7)And taking the orignal question and argumenting with chunks and sendig everything to LLM and to get back the answer we want 
    

