from RAG_Utility import process_document, answer_question

vectordb = process_document("sample.pdf")  

answer = answer_question(
    "What is this document about?",
    vectordb
)

print(answer)
