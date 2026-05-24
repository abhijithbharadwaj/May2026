#!/usr/bin/env python
# coding: utf-8

# In[32]:


# ---------------------------------------------------------------
# Cell 0.1 -- Install all dependencies with pinned minimum versions
# Safe to re-run. All packages are compatible with Python 3.10.
# ---------------------------------------------------------------

import subprocess, sys

packages = [
    "langchain>=0.3.0",
    "langchain-openai>=0.2.0",
    "langchain-community>=0.3.0",
    "langchain-core>=0.3.0",
    "langgraph>=0.2.0",
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.30.0",
    "pyngrok>=7.0.0",
    "python-dotenv>=1.0.0",
    "pydantic>=2.0.0",
    "langsmith>=0.1.0",
    "python-multipart>=0.0.9",
    "requests>=2.31.0",
]

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "--quiet"] + packages
)
print("All dependencies installed successfully.")


# In[36]:


# ---------------------------------------------------------------
# Cell 0.2 -- Load environment variables and validate all required keys
# The notebook stops here with a clear message if any key is missing.
# This prevents cryptic failures 10 cells later.
# ---------------------------------------------------------------

import os
import requests
from dotenv import load_dotenv

load_dotenv(override=True)

REQUIRED_KEYS = [
    "OPENAI_API_KEY",
    "LANGSMITH_API_KEY",
    "LANGSMITH_PROJECT",
    "NGROK_AUTH_TOKEN",
]

# Step 1 -- Check all keys are present in .env
missing = [key for key in REQUIRED_KEYS if not os.getenv(key)]
if missing:
    raise EnvironmentError(
        f"Missing required environment variables: {missing}\n"
        "Please check your .env file and re-run this cell."
    )

# Step 2 -- Validate OpenAI key format and authenticity
# A real OpenAI key starts with sk- and is at least 40 characters
openai_key = os.getenv("OPENAI_API_KEY")

print("Validating OpenAI API key...")
print(f"  Key preview  : {openai_key[:12]}...")
print(f"  Key length   : {len(openai_key)} characters")

# Format check
if openai_key.startswith("voc-"):
    OPENAI_BASE_URL = "https://openai.vocareum.com/v1"
else:
    OPENAI_BASE_URL = "https://api.openai.com/v1"

os.environ["OPENAI_BASE_URL"] = OPENAI_BASE_URL
os.environ["OPENAI_API_BASE"] = OPENAI_BASE_URL
#    raise EnvironmentError(
#        "Your OPENAI_API_KEY starts with 'voc-' -- this is a Vocareum key.\n"
#        "Vocareum keys only work inside Vocareum and will fail on Render and Cloud Run.\n"
#        "Fix: Replace with your personal OpenAI key from platform.openai.com"
#    )

if not openai_key.startswith("sk-"):
    raise EnvironmentError(
        f"Your OPENAI_API_KEY does not look like a valid OpenAI key.\n"
        f"Expected it to start with 'sk-' but got: {openai_key[:10]}...\n"
        "Fix: Check your .env file and paste the correct key from platform.openai.com"
    )

if len(openai_key) < 40:
    raise EnvironmentError(
        f"Your OPENAI_API_KEY looks too short ({len(openai_key)} characters).\n"
        "It may have been copied incorrectly -- truncated or missing characters.\n"
        "Fix: Recopy the full key from platform.openai.com"
    )

# Live check -- make a real call to OpenAI to confirm the key works
print("  Testing key against OpenAI API...")
try:
    response = requests.get(
        "https://openai.vocareum.com/v1",
        headers={"Authorization": f"Bearer {openai_key}"},
        timeout=10
    )
    if response.status_code == 200:
        print("  ✅ OpenAI key is valid and working")
    elif response.status_code == 401:
        raise EnvironmentError(
            "OpenAI returned 401 -- key is invalid or has been revoked.\n"
            "Fix: Generate a new key at platform.openai.com/api-keys"
        )
    elif response.status_code == 429:
        print("  ⚠️  OpenAI key is valid but rate limited -- you have hit your quota")
        print("      Check your usage at platform.openai.com/usage")
    else:
        print(f"  ⚠️  OpenAI returned unexpected status: {response.status_code}")
        print("      Key may still work -- proceed with caution")
except requests.exceptions.ConnectionError:
    print("  ⚠️  Could not reach OpenAI -- check internet connection")
    print("      Skipping live validation -- proceeding anyway")

print()

# Step 3 -- Enable LangSmith tracing
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGSMITH_PROJECT")

print("Environment validated. All required keys are present.")
print(f"LangSmith project : {os.getenv('LANGSMITH_PROJECT')}")


# In[34]:


# ---------------------------------------------------------------
# Cell 1.1 -- Validate all imports before writing application code
# If any import fails here, fix it before proceeding.
# Using LangChain 0.3+ import paths throughout -- legacy paths removed.
# ---------------------------------------------------------------

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import os, json, time, logging, threading, requests
from typing import Optional

print("All imports validated. Environment is ready.")


# In[27]:


"""
Production Banking Assistant
----------------------------
Features:
✅ GPT-4o-mini
✅ LangGraph MemorySaver
✅ Persistent Conversation History
✅ Tool Calling
✅ User Memory (username persistence)
✅ Multi-turn Context
✅ Proper Tool Execution

INSTALL:
pip install langgraph langchain-openai langchain-core

SET API KEY:
export OPENAI_API_KEY="your_key"
"""

from typing import TypedDict, Annotated
from datetime import datetime

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    AIMessage,
    ToolMessage
)

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode

# =========================================================
# LLM
# =========================================================

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key="voc-94472468517535046849896a11b83250eeb6.72700686",
    base_url="https://openai.vocareum.com/v1"
)

#print(llm.client.api_key)

# =========================================================
# DATABASE
# =========================================================

BANK_DB = {
    "users": {
        "abhijith": {
            "balance": 50000,
            "transactions": [
                {
                    "type": "credit",
                    "amount": 10000,
                    "time": "2026-05-01"
                }
            ]
        }
    }
}

# =========================================================
# TOOLS
# =========================================================

@tool
def check_balance(username: str) -> str:
    """Check account balance."""

    username = username.lower()

    user = BANK_DB["users"].get(username)

    if not user:
        return f"User '{username}' not found."

    return (
        f"{username}'s current balance "
        f"is ₹{user['balance']}"
    )

# ---------------------------------------------------------

@tool
def transfer_money(
    sender: str,
    receiver: str,
    amount: int
) -> str:
    """Transfer money between users."""

    sender = sender.lower()
    receiver = receiver.lower()

    sender_data = BANK_DB["users"].get(sender)

    if not sender_data:
        return "Sender account not found."

    if sender_data["balance"] < amount:
        return "Insufficient balance."

    # Create receiver if not exists
    if receiver not in BANK_DB["users"]:
        BANK_DB["users"][receiver] = {
            "balance": 0,
            "transactions": []
        }

    receiver_data = BANK_DB["users"][receiver]

    sender_data["balance"] -= amount
    receiver_data["balance"] += amount

    current_time = str(datetime.now())

    sender_data["transactions"].append({
        "type": "debit",
        "amount": amount,
        "time": current_time
    })

    receiver_data["transactions"].append({
        "type": "credit",
        "amount": amount,
        "time": current_time
    })

    return (
        f"₹{amount} transferred successfully "
        f"from {sender} to {receiver}"
    )

# ---------------------------------------------------------

@tool
def get_transactions(username: str) -> str:
    """Get transaction history."""

    username = username.lower()

    user = BANK_DB["users"].get(username)

    if not user:
        return "User not found."

    txns = user["transactions"]

    if not txns:
        return "No transactions available."

    result = f"Recent transactions for {username}:\n"

    for txn in txns[-5:]:
        result += (
            f"- {txn['type']} "
            f"₹{txn['amount']} "
            f"on {txn['time']}\n"
        )

    return result

# =========================================================
# TOOLS
# =========================================================

tools = [
    check_balance,
    transfer_money,
    get_transactions
]

llm_with_tools = llm.bind_tools(tools)

tool_node = ToolNode(tools)

# =========================================================
# STATE
# =========================================================

class State(TypedDict):
    messages: Annotated[list, add_messages]

# =========================================================
# SYSTEM PROMPT
# =========================================================

SYSTEM_PROMPT = """
You are a smart banking assistant.

IMPORTANT RULES:
- Remember the user's name throughout conversation.
- If user says:
  "My name is X"
  store and use it later.
- If user asks:
  "check my balance"
  infer username from memory.
- If user asks:
  "show transactions"
  infer username from memory.
- Be conversational.
- Do not repeatedly ask for username if already known.
"""

# =========================================================
# CHATBOT NODE
# =========================================================

def chatbot(state: State):

    messages = [
        SystemMessage(content=SYSTEM_PROMPT)
    ] + state["messages"]

    response = llm_with_tools.invoke(messages)

    return {
        "messages": [response]
    }

# =========================================================
# ROUTER
# =========================================================

def should_continue(state: State):

    last_message = state["messages"][-1]

    if last_message.tool_calls:
        return "tools"

    return END

# =========================================================
# GRAPH
# =========================================================

graph_builder = StateGraph(State)

graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("tools", tool_node)

graph_builder.set_entry_point("chatbot")

graph_builder.add_conditional_edges(
    "chatbot",
    should_continue
)

graph_builder.add_edge("tools", "chatbot")

# =========================================================
# MEMORY
# =========================================================

memory = MemorySaver()

graph = graph_builder.compile(
    checkpointer=memory
)

# =========================================================
# CHAT LOOP
# =========================================================

def chat():

    print("\n🏦 Banking Assistant Started")
    print("Type 'exit' to quit\n")

    thread_id = "user-session-001"

    while True:

        user_input = input("You: ")

        if user_input.lower() == "exit":
            break

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        response = graph.invoke(
            {
                "messages": [
                    HumanMessage(content=user_input)
                ]
            },
            config=config
        )

        # Find latest AI response
        for msg in reversed(response["messages"]):
            if isinstance(msg, AIMessage):
                print(f"\nAssistant: {msg.content}\n")
                break

# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":
    chat()


# In[39]:


get_ipython().system('jupyter nbconvert --to script DeployDemoAgent.ipynb')


# In[30]:


import base64 as _b64
import ast as _ast

file_path = "DeployDemoAgent.py"

with open(file_path, "rb") as f:
    _ENCODED = _b64.b64encode(f.read()).decode("utf-8")

print(_ENCODED)

_app_source = _b64.b64decode(_ENCODED).decode('utf-8')

with open('DeployDemoAgent.py', 'w') as _f:
    _f.write(_app_source)

# Verify the written file parses correctly before moving on
try:
    _ast.parse(_app_source)
    print('DeployDemoAgent.py written and verified.')
    print(f'Lines: {len(_app_source.splitlines())}')
    print('Ready for uvicorn, Render, Docker, and Cloud Run.')
except SyntaxError as _e:
    raise RuntimeError(
        f'DeployDemoAgent.py has a syntax error at line {_e.lineno}: {_e.msg}'
    )


# In[38]:


# ---------------------------------------------------------------
# Cell 3.1 -- Start the FastAPI server in a background thread
#
# Three common reasons this cell fails in Vocareum:
#   1. shopassist_app.py not yet written to disk (run Cell 2.4 first)
#   2. uvicorn cannot find the module (CWD not in sys.path)
#   3. Server crashes silently on import error (missing package)
#
# This cell handles all three cases explicitly.
# ---------------------------------------------------------------

import uvicorn
import threading
import time
import requests
import sys
import os

APP_FILE = 'DeployDemoAgent.py'
APP_PORT = 8000

# Guard 1: confirm app file exists before starting
# If this fails, go back and run Cell 2.4 first
if not os.path.exists(APP_FILE):
    raise FileNotFoundError(
        f"{APP_FILE} not found in: {os.getcwd()}\n"
        'Run Cell 2.4 first to write the app file to disk.'
    )
print(f'Found {APP_FILE} in {os.getcwd()}')

# Guard 2: ensure CWD is on sys.path so uvicorn can import the module
# Vocareum sometimes sets a working directory that is not on sys.path
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())

# Guard 3: capture thread errors so they surface in the notebook
# Without this, a crash in the thread is invisible -- you only see ConnectionError
server_errors = []

def start_server():
    try:
        uvicorn.run(
            'DeployDemoAgent:app',
            host='0.0.0.0',
            port=APP_PORT,
            log_level='warning',  # Suppress access logs -- app uses JSON logger
            reload=False,         # Never True in a notebook thread
        )
    except Exception as e:
        server_errors.append(str(e))

server_thread = threading.Thread(target=start_server, daemon=True)
server_thread.start()

# Poll with retries instead of a fixed sleep
# Vocareum environments vary -- some start in 1s, some need up to 10s
print(f'Waiting for server on port {APP_PORT}...')
MAX_WAIT_SECONDS = 15

for attempt in range(MAX_WAIT_SECONDS * 2):
    time.sleep(0.5)

    # Surface any thread crash immediately rather than waiting the full timeout
    if server_errors:
        raise RuntimeError(
            f'Server failed to start: {server_errors[0]}\n'
            'Likely cause: missing package. Run Cell 0.1 to reinstall dependencies.'
        )

    try:
        health = requests.get(f'http://localhost:{APP_PORT}/health', timeout=2)
        if health.status_code == 200:
            print(f'Server ready after {(attempt + 1) * 0.5:.1f}s')
            print(f'Health check: {health.json()}')
            break
    except requests.exceptions.ConnectionError:
        pass  # Server not ready yet -- keep polling
else:
    raise TimeoutError(
        f'Server did not respond within {MAX_WAIT_SECONDS} seconds.\n'
        'Fix: (1) Kernel > Restart Kernel, (2) re-run Cell 2.4, (3) re-run this cell.'
    )

