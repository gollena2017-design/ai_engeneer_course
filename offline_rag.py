"""
Offline RAG — повністю локальний RAG-асистент без доступу до зовнішніх API.

Компоненти:
  • OllamaEmbeddings(model="bge-m3") — локальні ембедінги
  • LanceDB — локальна векторна база (папка .lancedb)
  • ChatOllama(model="llama3.2") — локальна текстова LLM
  • LCEL-ланцюжок: Retriever -> Prompt -> Local LLM -> Output
"""

import os
import sys

import lancedb
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import LanceDB
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_FILE = "private_data.txt"
DB_DIR = ".lancedb"
TABLE_NAME = "offline_private_data"


def build_vectorstore():
    if not os.path.exists(DATA_FILE):
        sys.exit(f"Помилка: файл {DATA_FILE} не знайдено.")

    with open(DATA_FILE, "r", encoding="utf-8") as fh:
        text = fh.read()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    documents = [
        Document(page_content=chunk, metadata={"source": DATA_FILE})
        for chunk in chunks
    ]

    embeddings = OllamaEmbeddings(model="bge-m3")
    db = lancedb.connect(DB_DIR)

    try:
        if TABLE_NAME in db.table_names():
            db.drop_table(TABLE_NAME)
    except Exception:
        pass

    vectorstore = LanceDB.from_documents(
        documents,
        embeddings,
        connection=db,
        table_name=TABLE_NAME,
    )
    print(f"Завантажено {len(documents)} чанків у локальну LanceDB.")
    return vectorstore


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def main():
    print("Ініціалізація локальних ембедінгів bge-m3 та бази LanceDB...")
    vectorstore = build_vectorstore()

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # Локальна LLM через Ollama
    llm = ChatOllama(model="llama3.2", temperature=0.0)

    prompt = ChatPromptTemplate.from_template(
        "Ти конфіденційний асистент. Дай відповідь на запитання, "
        "базуючись лише на цьому тексті: {context}. Запитання: {question}"
    )

    # LCEL: Retriever -> Prompt -> Local LLM -> Output
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print("\n=== ОФЛАЙН-АСИСТЕНТ ГОТОВИЙ (працює локально) ===")
    print("Задайте запитання про приватні дані (або 'exit' для виходу).")

    while True:
        try:
            question = input("\nВи: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nВихід...")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "вихід"}:
            print("Асистент: До побачення!")
            break

        try:
            answer = rag_chain.invoke(question).strip()
        except Exception as exc:
            print(f"Помилка запиту: {exc}")
            continue

        print(f"Асистент: {answer}")


if __name__ == "__main__":
    main()


# ============================================================================
# ПРИКЛАДИ ЗАПИТІВ ТА ВІДПОВІДЕЙ (перевірка, що бот цитує private_data.txt)
# Локальна модель: llama3.2 (Ollama), ембедінги: bge-m3
# ============================================================================
# Запит 1: Скільки триватиме операція «Фенікс» і хто її очолює?
# Відповідь: Операция "Фенікс" триватиме 36 місяців, а її очоліває директор
#            операції - доктор Олена Марченко.
#
# Запит 2: Який загальний бюджет операції «Фенікс»?
# Відповідь: Загальний бюджет операції "Фенікс" становить 2,4 мільярда доларів.
#
# Запит 3: Що таке сховище «Ковчег-9»?
# Відповідь: Сховище "Ковчег-9" - це архівний резервуар для збереження
#            архівів та резервного центру управління.
# ============================================================================
