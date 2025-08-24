from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate 
from vector import retriever # Make sure 'retriever' is correctly imported

model = OllamaLLM(model="mistral")

template = """
You are an expert in answering questions about social engineering attacks.
Your answers should be based only on the information provided in the relevant attack scenarios.

Here are some relevant attack scenarios:
{scenarios}

Here is the question to answer: {question}
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

while True:
    print("\n\n-----------------------------------------")
    question = input("Ask your question (q to quit): ")
    print("\n\n")
    if question == "q":
        break
    
    # 🔍 Step 1: Retrieve only relevant documents
    retrieved_docs = retriever.invoke(question)
    
    # 📝 Step 2: Format the retrieved documents into text for the LLM
    scenarios_text = "\n".join(
        [f"- {doc.page_content} (Vector: {doc.metadata['vector']}, Principle: {doc.metadata['principle']})"
         for doc in retrieved_docs]
    )
    
    # 🤖 Step 3: Run the question through the chain
    result = chain.invoke({"scenarios": scenarios_text, "question": question})
    print(result)