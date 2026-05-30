
import os 
from dotenv import load_dotenv

load_dotenv()

api_key=os.getenv("OPEN_AI_KEY")
print(api_key)

from youtube_transcript_api import YouTubeTranscriptApi,TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings ,ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel,RunnablePassthrough,RunnableLambda
from langchain_core.output_parsers import StrOutputParser



video_id: str = "Gfr50f6ZBvo"  # only the ID, not full URL
yt_api_instance = YouTubeTranscriptApi()

try:

    transcript_list = yt_api_instance.fetch(video_id,languages=["en"])

    transcript = " ".join(chunk.text for chunk in transcript_list)
    
    print(transcript)
    print("---" * 100)

except TranscriptsDisabled:
    print("No captions available for this video.")
    

# Text Splitter

splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
chunks=splitter.create_documents([transcript])

print(len(chunks))

# Embedding Generation and storing in vector store

embeddings=OpenAIEmbeddings(model="text-embedding-3-small",api_key=api_key)
vector_store=FAISS.from_documents(chunks,embedding=embeddings)

print(vector_store.index_to_docstore_id)

# Retrieval 

retriever=vector_store.as_retriever(search_type="similarity",search_kwargs={'k':4})
print(retriever)

# Augmentation 
llm=ChatOpenAI(model="gpt-40-mini",temperature=0.2,api_key=api_key)

# Prompt for llm

template="""You are the helpful assistant. Answer ONLY from the provided transcript context.
if the context is insufficient , just say you dont know .
{context}
Question:{Question}
"""
prompt= PromptTemplate(template=template,input_variables=['context','Question'])

question="Is the topic related to the aliens , if yes then what was discussed "
retrieved_docs=retriever.invoke(question)

context_text="\n\n".join(doc.page_content for doc in retrieved_docs)
final_prompt=prompt.invoke({'context':context_text,"question":question})

answer=llm.invoke(final_prompt)
print(answer.content)



# Building a chain


def format_docs(retrieved_docs):
    context_text="\n\n".join(doc.page_content for doc in retrieved_docs)
    return context_text


parallel_chain=RunnableParallel({'context':retriever | RunnableLambda(format_docs),'question':RunnablePassthrough()})
parallel_chain.invoke('who is demis')
parser=StrOutputParser()

main_chain=parallel_chain | prompt | llm |parser

result=main_chain.invoke('Can you summarize the video')
print(result)

