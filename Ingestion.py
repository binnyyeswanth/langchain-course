
import asyncio
import os
import re # for the regrular expressions 
import ssl # making a secure connection to a website or server
from typing import Any,Dict,List

import certifi #get the vaild certificate so we can attach to our HTTP request 
import requests # request to download the LLM.txt file
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter #LngChian helper class which is going to help us split the documents
from langchain_chroma import Chroma #which is going to be chrama vector store in caise you want to index every thing locally 
from langchain_core.documents import Document #Document is a LangChain object that holds a piece of text and extra details about it, called metadata—for example, where the text came from.
#LangChain can then split, embed, and index that text. Example:
#Document(page_content="Some text", metadata={"source": "guide.pdf"})
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore # which is cloude base vector store 
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap # Main driver get the Lngchain documentaion

#impoirting the all the logging function from logger.pyfile 
from logger import (Colors,log_error,log_header,log_info,log_success,log_warning)
load_dotenv()

# Configure SSL context to use certifi certificates, This is make tons of req to Tavali API
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    show_progress_bar=False,
    chunk_size=50,
    retry_min_seconds=10,
)
#code only sets up an embedder, we initilaze the Open AI embedding class
#model="text-embedding-3-small": which OpenAI embedding model to use
#show_progress_bar=False: don’t show a progress bar
# chunk_size=50 : This is going tp limit how many text teams langchian document going to embeded at evry request we send to Open Ai 
#retry_min_seconds=10: wait at least 10 seconds before retrying a failed API request.

# vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings) # loacl chroma db vevtor store , persist_directory= where its going to be stored 
vectorstore = PineconeVectorStore(
    index_name="langchain-docs", embedding=embeddings
)



#It creates a LangChain connection to the Pinecone index named langchain-docs and tells it to use embeddings for text.
 #PineconeVectorStore(...) sets up access to the existing langchain-docs Pinecone index and tells LangChain which embeddings object to use when storing or searching text.
tavily_extract = TavilyExtract() #TavilyExtract() prepares a tool to extract content from web pages.
tavily_map = TavilyMap(max_depth=5, max_breadth=20, max_pages=1000) #TavilyMap(...) prepares a tool to discover a site’s pages: up to 5 levels deep, 20 links wide, and 1,000 pages total.
tavily_crawl = TavilyCrawl() #TavilyCrawl() prepares a tool to crawl a site and gather page content.

LLMS_TXT = "https://docs.langchain.com/llms.txt"

#This is going to finfd the every page of the Langchain python documant
def get_documentation_urls() -> List[str]:
    """Find every LangChain Python docs page through the site's llms.txt."""
    llms_txt = requests.get(LLMS_TXT, timeout=30).text # downamlaod LL.txt file 
    python_line = next(line for line in llms_txt.splitlines() if "Build / Python" in line) #Find the line of the Python documention index 
    python_index = re.search(r"\((https://\S+?\.txt)\)", python_line).group(1) # we take the link witha regular expression and download the index 
    index = requests.get(python_index, timeout=30).text
    urls = re.findall(r"\((https://docs\.langchain\.com/\S+?\.md)\)", index) # Now we pull out every link that ends with .md 
    return [url for url in urls if "/oss/python/" in url] #We want to keep only page under OSS/Python which is pythin dicumention 

#Slips our list of URLS into the batches of 20 , each batch is ging to be one request to tavaily Extract
def chunk_urls(urls: List[str], chunk_size: int = 20) -> List[List[str]]:
    """Split the URLs into batches for TavilyExtract."""
    return [urls[i : i + chunk_size] for i in range(0, len(urls), chunk_size)]

#This Coroutie extract one batch
async def extract_batch(urls: List[str], batch_num: int) -> List[Dict[str, Any]]:
    """Extract one batch of URLs with TavilyExtract."""
    log_info(f"🔄 TavilyExtract: Processing batch {batch_num} with {len(urls)} URLs") #Tavily extaract with an invoke and list of URLS 
    response = await tavily_extract.ainvoke(input={"urls": urls})
    results = response.get("results", []) #Each result holds the URLS of teh page 
    log_success(f"TavilyExtract: Completed batch {batch_num} - {len(results)} pages")
    return results

#This coroutine is going to extract all of the bactches concurrently 
async def async_extract(url_batches: List[List[str]]) -> List[Document]:
    """Extract all batches concurrently and turn each page into a LangChain Document."""
    log_header("DOCUMENT EXTRACTION PHASE")
    tasks = [extract_batch(batch, i + 1) for i, batch in enumerate(url_batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True) 
    #Creste the Task for for every bactch and run all of then same time 

    all_docs = []
    for batch_num, batch_results in enumerate(results, start=1):
        if isinstance(batch_results, Exception):
            log_error(f"TavilyExtract: Batch {batch_num} failed - {batch_results}")
            #If the batch failed we log it and we continue with teh rest 
            continue
        for result in batch_results:
            if not result.get("raw_content"):
                log_warning(f"TavilyExtract: Skipping {result.get('url')} - no content")
                #We skil it we loh it with a warining 
                continue
            all_docs.append(
                Document(
                    page_content=result["raw_content"],
                    metadata={"source": result["url"]},
                )
                #for each page we create the langchain document , In meta data we are putting the sorce key woth URl 
            )
    log_success(f"TavilyExtract: Extracted {len(all_docs)} documents")
    return all_docs


#Input is going to List of document ,
# This coroutie is going to take all teh documant  and its going to batch index them into the vector store 


async def index_documents_async(documents: List[Document], batch_size: int = 50):
    """Process documents in batches asynchronously."""
    log_header("VECTOR STORAGE PHASE")
    log_info(
        f"📚 VectorStore Indexing: Preparing to add {len(documents)} documents to vector store",
        Colors.DARKCYAN,
    )

    # Create batches
    batches = [
        documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
    ] #batch is the list is list of documents ,we going to slip the original list into batches with the  batch size 

    log_info(
        f"📦 VectorStore Indexing: Split into {len(batches)} batches of {batch_size} documents each"
    )

    # Process all batches concurrently
    # This coroutie is going to recive a batch which is the list of documents 
    async def add_batch(batch: List[Document], batch_num: int):
        try:
            await asyncio.to_thread(vectorstore.add_documents, batch) 
            #This line sends the documents in batch to the vector store
            #vectorstore.add_documents(batch) adds them (and typically creates their embeddings).
            #asyncio.to_thread(...) runs that regular, blocking function in a background thread so it doesn’t block the async event loop.
            log_success(
                f"VectorStore Indexing: Successfully added batch {batch_num}/{len(batches)} ({len(batch)} documents)"
            )
        except Exception as e:
            log_error(f"VectorStore Indexing: Failed to add batch {batch_num} - {e}")
            return False
        return True

    # Process batches concurrently
    tasks = [add_batch(batch, i + 1) for i, batch in enumerate(batches)]
    #Here we are going to enu,erate ove the batches , we are going to get the number for every batch 
    #we want to create for each batch a coroutine of the add batch,which is going to recive the batch and batch number , 
    # Now is going to hold the list of cooroutine of all the batches that we need to index 

    results = await asyncio.gather(*tasks, return_exceptions=True)
    #asyncio.gather(...) runs those operations(coreotune) concurrently and Index all the document into our vector store 

    # Count successful batches
    successful = sum(1 for result in results if result is True)

    if successful == len(batches):
        log_success(
            f"VectorStore Indexing: All batches processed successfully! ({successful}/{len(batches)})"
        )
    else:
        log_warning(
            f"VectorStore Indexing: Processed {successful}/{len(batches)} batches successfully"
        )



async def main():
    """Main async function to orchestaret teh entric preocess """
    log_header("DOCUMENTATION INGESTION PIPELINE")

    log_info(f"📄 llms.txt: Reading the documentation index from {LLMS_TXT}", Colors.PURPLE) # Reading the LLm .txt file 
    urls = get_documentation_urls() #Docment URLS 
    log_success(f"llms.txt: Found {len(urls)} documentation pages")

    url_batches = chunk_urls(urls, chunk_size=20) #Silpt them into the batches 
    all_docs = await async_extract(url_batches)

    # we take the langChain docuention LLM.txt file we extract every page with tavily extarct and loaded into langchain document 
    # Now we want to take each document and we want to checunk it up to smaller pieces  so we can index the in verctor store 
    # Split documents into chunks
    log_header("DOCUMENT CHUNKING PHASE")
    log_info(
        f"✂️  Text Splitter: Processing {len(all_docs)} documents with 4000 chunk size and 200 overlap",
        Colors.YELLOW,
    )
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200) 
    # Chuncking process going to happen using this break long text into chunks of about 4,000 characters, with 200 characters repeated between neighboring chunks so context isn’t lost at the boundaries
    #Its going to simatically chuck our documants
    splitted_docs = text_splitter.split_documents(all_docs)
    #This takes the documents in all_docs, splits their text into smaller pieces using text_splitter, and stores the resulting documents in splitted_docs
    #After this step documents are going to chucked uo 
    log_success(
        f"Text Splitter: Created {len(splitted_docs)} chunks from {len(all_docs)} documents"
    )

    # Process documents asynchronously
    await index_documents_async(splitted_docs, batch_size=500)
    #This calls index_documents_async with splitted_docs and a batch size of 500. It groups the split documents into batches of up to 500, adds each batch to the vector store, and waits for indexing to finish.
    # we cant go back to vector to the text that it reperesents , emdding function is the one way function 
    # So when we retrive from the vactor store  we get back the text and not only the vector 
    log_header("PIPELINE COMPLETE")
    log_success("🎉 Documentation ingestion pipeline finished successfully!")
    log_info("📊 Summary:", Colors.BOLD)
    log_info(f"   • URLs found: {len(urls)}")
    log_info(f"   • Documents extracted: {len(all_docs)}")
    log_info(f"   • Chunks created: {len(splitted_docs)}")



if __name__=="__main__":
    asyncio.run(main())