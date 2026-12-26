import os # to read env varible 

from dotenv import load_dotenv # to load evn from the .evn file 
from pinecone import Pinecone, ServerlessSpec #ServerlassSpe where the indexes are going to hosted 

load_dotenv() # To call the varible are ready 

if __name__ == "__main__":
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])# creatd the pinecone clinet with the API key 
    index_name = os.environ["INDEX_NAME"]  # it is comming form the envirment as well 

    if pc.has_index(index_name): # Has index chec wheather this index name is already exit in the pinecone 
        print(f"Index '{index_name}' found, deleting...") # if  it exits it printed we found it 
        pc.delete_index(index_name) # And we delete it and every run start with fresh 

    pc.create_index(
        name=index_name,
        vector_type="dense",
        dimension=1536,  # OpenAIEmbeddings default (text-embedding-3-small)
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"), 
    ) # it create  the index , vector type is dense , dense vector is a list of numbers that capture the meaing of the text , 
      #test with the similar meaning that vectors sit close to gether  even they shared no words in common 
      #metrics is how pinecone measure the how similur the two vectors are , cosine mesure the angle between two vwctors 
      #spec say where the index is hosted in a cloud or a region 
    print(f"Index '{index_name}' created")
