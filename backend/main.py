import json
import requests
import shutil
import logging
import time
from bs4 import BeautifulSoup
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain_ollama import OllamaLLM as Ollama
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from fastapi.middleware.cors import CORSMiddleware
from langchain.agents import tool, AgentExecutor
from langchain.agents.format_scratchpad import format_log_to_str
from langchain.agents.output_parsers import ReActSingleInputOutputParser
from langchain.tools.render import render_text_description
import asyncio
from typing import Any
from langchain.callbacks.base import BaseCallbackHandler

from encryption import encrypt_text, decrypt_text

# --- SETUP THOROUGH LOGGING ---
# Configure logger to write to a file and the console
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] (%(module)s:%(lineno)d) - %(message)s",
    handlers=[
        logging.FileHandler("ai_browser.log", mode='a'), # Append to the log file
        logging.StreamHandler() # Also print to console
    ]
)
logging.info("Initializing AI-Browser Backend...")

# --- Pydantic Models ---
class IndexRequest(BaseModel): page_content: str
class SearchRequest(BaseModel): query: str

# --- WebSocket Callback Handler with Enhanced Logging ---
class WebSocketCallbackHandler(BaseCallbackHandler):
    def __init__(self, websocket: WebSocket, request_id: str):
        self.websocket = websocket
        self.request_id = request_id

    def on_agent_action(self, action: Any, **kwargs: Any) -> Any:
        log_msg = f"[{self.request_id}] Agent Action: Tool='{action.tool}', Input='{action.tool_input}'"
        logging.info(log_msg)
        asyncio.run(self.websocket.send_text(json.dumps({"type": "thought", "data": f"Using Tool: {action.tool}"})))

    def on_tool_end(self, output: str, **kwargs: Any) -> Any:
        log_msg = f"[{self.request_id}] Tool Observation (truncated): {decrypt_text(output[:150])}..."
        logging.info(log_msg)
        asyncio.run(self.websocket.send_text(json.dumps({"type": "thought", "data": "Observing result..."})))

# --- FastAPI App & AI Components ---
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

DB_PATH = "./chroma_db"
try:
    llm = Ollama(model="gemma3:1b-qat")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    retriever = vectorstore.as_retriever()
    logging.info("Successfully loaded LLM, embeddings, and vector store.")
except Exception as e:
    logging.critical(f"FATAL: Could not initialize AI components. Error: {e}")
    # In a real app, you might exit here.

# --- Agent Tools Definition ---
@tool
def contextual_qa(query: str) -> str:
    """Answers questions about the content of the current web page."""
    logging.info(f"Executing contextual_qa tool with query: '{query}'")
    docs = retriever.get_relevant_documents(query)
    if not docs:
        logging.warning("No relevant documents found in contextual_qa.")
        return "No relevant context was found on the page to answer this question."
    decrypted_context = "\n".join([decrypt_text(doc.page_content) for doc in docs])
    prompt = f"Answer the question '{query}' based only on this context:\n\n{decrypted_context}"
    return llm.invoke(prompt)

@tool
def web_search_tool(query: str) -> str:
    """Searches the public internet for general knowledge."""
    logging.info(f"Executing web_search_tool with query: '{query}'")
    search_url = f"https://html.duckduckgo.com/html/?q={query}"
    try:
        response = requests.get(search_url, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(response.text, 'html.parser')
        snippets = [tag.get_text(strip=True) for tag in soup.find_all('a', class_='result__snippet')]
        result = " ".join(snippets[:4]) if snippets else "No results found."
        logging.info(f"Web search for '{query}' returned {len(result)} chars.")
        return result
    except Exception as e:
        logging.error(f"Web search tool failed for query '{query}': {e}")
        return f"Error during web search: {e}"

tools = [contextual_qa, web_search_tool]

# --- Agent Setup ---
prompt_template = PromptTemplate.from_template("""Answer the following questions as best you can. You have access to the following tools: {tools}
Use the following format:
Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
Thought: I now know the final answer
Final Answer: the final answer to the original input question
Begin!
Question: {input}
Thought:{agent_scratchpad}""")
prompt = prompt_template.partial(tools=render_text_description(tools), tool_names=", ".join([t.name for t in tools]))
agent_chain = RunnablePassthrough.assign(agent_scratchpad=lambda x: format_log_to_str(x["intermediate_steps"])) | prompt | llm | ReActSingleInputOutputParser()

# --- API Endpoints ---
@app.post("/index-page")
def index_page(request: IndexRequest):
    logging.info(f"Received request to index page content ({len(request.page_content)} characters).")
    try:
        encrypted_content = encrypt_text(request.page_content)
        vectorstore.add_texts(texts=[encrypted_content])
        logging.info("Successfully encrypted and indexed content.")
        return {"status": "success"}
    except Exception as e:
        logging.error(f"Failed to index page content: {e}", exc_info=True)
        return {"status": "error", "message": str(e)}

@app.post("/web-search")
def web_search_endpoint(request: SearchRequest):
    logging.info(f"Received direct web search request for: '{request.query}'")
    try:
        results = web_search_tool.func(request.query)
        return {"status": "success", "results": results}
    except Exception as e:
        logging.error(f"Direct web search failed: {e}", exc_info=True)
        return {"status": "error", "message": str(e)}

@app.post("/clear-memory")
def clear_memory():
    global vectorstore, retriever
    logging.warning("Received request to CLEAR AI MEMORY.")
    try:
        shutil.rmtree(DB_PATH)
        vectorstore = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
        retriever = vectorstore.as_retriever()
        logging.warning("AI memory has been successfully cleared and re-initialized.")
        return {"status": "success", "message": "AI memory cleared successfully."}
    except Exception as e:
        logging.error(f"Failed to clear memory: {e}", exc_info=True)
        return {"status": "error", "message": str(e)}

# --- WebSocket Endpoint ---
@app.websocket("/ws/ask-agent")
async def websocket_ask_agent(websocket: WebSocket):
    await websocket.accept()
    client_id = f"{websocket.client.host}:{websocket.client.port}"
    logging.info(f"WebSocket client connected: {client_id}")
    
    try:
        while True:
            query = await websocket.receive_text()
            request_id = f"req_{int(time.time() * 1000)}"
            logging.info(f"[{request_id}] Agent received query from {client_id}: '{query}'")
            
            # Re-init executor for each request to attach a unique callback handler
            agent_executor = AgentExecutor(
                agent=agent_chain, tools=tools, verbose=True,
                callbacks=[WebSocketCallbackHandler(websocket, request_id)],
                handle_parsing_errors=True
            )
            
            await websocket.send_text(json.dumps({"type": "thought", "data": "Thinking..."}))
            start_time = time.time()
            
            response = await asyncio.to_thread(agent_executor.invoke, {"input": query})
            
            end_time = time.time()
            duration = end_time - start_time
            
            final_answer = response.get('output')
            logging.info(f"[{request_id}] Agent execution finished in {duration:.2f} seconds. Final Answer: '{final_answer}'")
            await websocket.send_text(json.dumps({"type": "response", "data": final_answer}))
            
    except WebSocketDisconnect:
        logging.info(f"WebSocket client disconnected: {client_id}")
    except Exception as e:
        logging.error(f"Error in WebSocket session for {client_id}: {e}", exc_info=True)
        await websocket.send_text(json.dumps({"type": "error", "data": str(e)}))

logging.info("AI-Browser Backend initialization complete. Ready for connections.")
