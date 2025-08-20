import os
import requests
import json
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
# --- Configuration ---
# The URL of the running playwright-mcp server
MCP_SERVER_URL = "http://localhost:8931/mcp"


# --- Tool Definitions ---
# We define a separate tool for each browser action we want the LLM to be able to take.

@tool
def navigate_to_url(url: str) -> str:
    """Navigates to a specific URL in the browser."""
    print(f"--- Navigating to {url} ---")
    payload = {
        "jsonrpc": "2.0",
        "method": "browser_navigate",
        "params": {"url": url},
        "id": 1
    }
    response = requests.post(MCP_SERVER_URL, json=payload)
    return response.json().get("result", "Navigation successful.")

@tool
def get_page_snapshot() -> str:
    """Captures an accessibility snapshot of the current page. This snapshot contains element references ('ref' IDs) that are required for clicking and typing. Analyze the snapshot to find the 'ref' of the element you want to interact with."""
    print("--- Getting page snapshot ---")
    payload = {
        "jsonrpc": "2.0",
        "method": "browser_snapshot",
        "params": {},
        "id": 2
    }
    response = requests.post(MCP_SERVER_URL, json=payload)
    # We return the snapshot as a string for the LLM to process.
    return json.dumps(response.json().get("result", {}))

@tool
def type_text(ref: str, text: str, element_description: str) -> str:
    """Types text into an element, identified by its 'ref' from the page snapshot."""
    print(f"--- Typing '{text}' into element with ref '{ref}' ({element_description}) ---")
    payload = {
        "jsonrpc": "2.0",
        "method": "browser_type",
        "params": {
            "ref": ref,
            "text": text,
            "element": element_description # Human-readable description for permission
        },
        "id": 3
    }
    response = requests.post(MCP_SERVER_URL, json=payload)
    return response.json().get("result", "Text typed successfully.")

@tool
def click_element(ref: str, element_description: str) -> str:
    """Clicks an element, identified by its 'ref' from the page snapshot."""
    print(f"--- Clicking element with ref '{ref}' ({element_description}) ---")
    payload = {
        "jsonrpc": "2.0",
        "method": "browser_click",
        "params": {
            "ref": ref,
            "element": element_description # Human-readable description for permission
        },
        "id": 4
    }
    response = requests.post(MCP_SERVER_URL, json=payload)
    return response.json().get("result", "Click successful.")


# --- Main Application Logic ---
def main():
    if not os.environ.get("OPENAI_API_KEY", "").startswith("sk-"):
        print("Please set your OpenAI API key in the script.")
        return

    # The user's test case
    user_test_case = """
    1. Go to the website "https://www.imdb.com/".
    2. Find the input box for searching and type "interstellar".
    3. Click the search button.
    4. After the new page loads, verify that the text "Search \"interstellar\"" is present.
    """

    tools = [navigate_to_url, get_page_snapshot, type_text, click_element]

    # A more detailed prompt to guide the agent's reasoning process.
    prompt_template = """
    You are a web automation assistant. You must execute a user's test case step-by-step.
    You have access to the following tools:

    {tools}

    **IMPORTANT WORKFLOW:**
    1. To interact with an element (like clicking or typing), you **MUST** first use the `get_page_snapshot` tool.
    2. From the JSON snapshot output, identify the correct element based on its properties (like 'role', 'name', 'children' text).
    3. Extract the `ref` ID of that element.
    4. Use that `ref` ID with the `click_element` or `type_text` tool.

    Use the following format:

    Question: The user's request you must handle.
    Thought: You should always think about what to do.
    Action: The action to take, should be one of [{tool_names}].
    Action Input: The input to the action.
    Observation: The result of the action.
    ... (this Thought/Action/Action Input/Observation can repeat N times)
    Thought: I have now completed all the steps of the user's test case.
    Final Answer: A summary of the actions taken to complete the test case.

    Begin!

    Question: {input}
    {agent_scratchpad}
    """
    prompt = PromptTemplate.from_template(prompt_template)

    llm = OpenAI(model="gpt-4o-mini",temperature=0)
    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)

    print("Executing the test case...")
    agent_executor.invoke({"input": user_test_case})
    print("\nExecution finished.")


if __name__ == "__main__":
    main()
