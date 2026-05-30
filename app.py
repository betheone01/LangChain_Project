import os
import re
import streamlit as st

from dotenv import load_dotenv

from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)
from langchain_core.output_parsers import StrOutputParser


load_dotenv()

api_key = os.getenv("OPEN_AI_KEY")


st.set_page_config(
    page_title="YouTube RAG Assistant",
    layout="wide"
)

st.title("🎥 YouTube Video Chat")
st.markdown("Ask questions about any YouTube video transcript")


# ------------------------
# Session State
# ------------------------

if "chain" not in st.session_state:
    st.session_state.chain = None

if "video_processed" not in st.session_state:
    st.session_state.video_processed = False


# ------------------------
# URL Input
# ------------------------

youtube_url = st.text_input(
    "Enter YouTube URL",
    placeholder="https://www.youtube.com/watch?v=xxxx"
)


def extract_video_id(url):

    match = re.search(
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",
        url
    )

    return match.group(1) if match else None


# ------------------------
# Process Button
# ------------------------

if st.button("Process Video"):

    if not youtube_url:
        st.error("Please enter a YouTube URL")
        st.stop()

    video_id = extract_video_id(youtube_url)

    if not video_id:
        st.error("Invalid YouTube URL")
        st.stop()

    try:

        with st.spinner("Fetching transcript..."):

            yt_api = YouTubeTranscriptApi()

            transcript_list = yt_api.fetch(
                video_id,
                languages=["en"]
            )

            transcript = " ".join(
                chunk.text
                for chunk in transcript_list
            )

        st.success("Transcript Loaded")

        # Split

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        docs = splitter.create_documents(
            [transcript]
        )

        st.write(
            f"Chunks Created: {len(docs)}"
        )

        # Embeddings

        with st.spinner("Creating embeddings..."):

            embeddings = OpenAIEmbeddings(
                model="text-embedding-3-small",
                api_key=api_key
            )

            vector_store = FAISS.from_documents(
                docs,
                embeddings
            )

            retriever = vector_store.as_retriever(
                search_kwargs={"k": 4}
            )

        llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.2,
            api_key=api_key
        )

        template = """
You are a helpful assistant.

Answer ONLY from the transcript.

If information is not available,
say "I don't know".

Context:
{context}

Question:
{question}
"""

        prompt = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )

        def format_docs(docs):

            return "\n\n".join(
                doc.page_content
                for doc in docs
            )

        chain = (
            RunnableParallel(
                {
                    "context":
                        retriever
                        | RunnableLambda(format_docs),

                    "question":
                        RunnablePassthrough()
                }
            )
            | prompt
            | llm
            | StrOutputParser()
        )

        st.session_state.chain = chain
        st.session_state.video_processed = True

    except Exception as e:
        st.error(str(e))


# ------------------------
# Chat Area
# ------------------------

if st.session_state.video_processed:

    st.divider()

    question = st.text_input(
        "Ask a question about the video"
    )

    if st.button("Ask"):

        with st.spinner("Thinking..."):

            answer = st.session_state.chain.invoke(
                question
            )

            st.markdown("### Answer")
            st.write(answer)