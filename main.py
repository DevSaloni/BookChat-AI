from pathlib import Path
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    persist_directory=str(Path(__file__).resolve().parent / "chroma_db"),
    embedding_function=embedding_model
)

retriever = vectorstore.as_retriever(
    search_type = "mmr",
    search_kwargs ={
        "k":4,
        "fetch_k":10,
        "lambda_mult":0.5
    }
)

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

#prompt template 
prompt = ChatPromptTemplate.from_messages(
    [
        ("system" ,
        """ you  are helpful Ai assistant.
        use Only the prvided context to answer the questions
        if the answer is not present in the context,
        asy:"l could not find the answer in the document
         """),
        
        ("human",
        """Context:{context}

        Question:{question}
         
        """
        )
    ]
)

print("rang system created")

print("print 0 to exit")

while True:
    query = input("You: ")
    if query == "0":
        break

    docs = retriever.invoke(query)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    final_prompt = prompt.invoke({
        "context":context,
        "question":query
    })

    response = llm.invoke(final_prompt)

    print(f"\n AI: {response.content}")

