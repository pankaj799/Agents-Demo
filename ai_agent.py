#Step 1 : setup API keys for Groq, OpenAI and Tavily
import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

#Step 2 : Setup LLM & Tools.

from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

openai_llm = ChatOpenAI(model_name="gpt-4o-mini")
groq_llm = ChatGroq(model_name="llama-3.3-70b-versatile")

search_tools = TavilySearch(max_results=2)

#Step 3 : Setup AI agent with Search tool functionality. 

from langgraph.prebuilt import create_react_agent

from langchain_core.messages import HumanMessage
from langchain_core.messages.ai import AIMessage

system_prompt = "Act as a AI chatbot who is smart and friendly"

def get_response_from_ai_agent(llm_id, query, allow_search, system_prompt, provider):
    if provider.lower() == "groq":
        llm = ChatGroq(model=llm_id)
    elif provider.lower() == "openai":
        llm = ChatOpenAI(model=llm_id)
    else:
        raise ValueError(f"Invalid provider: {provider}. Must be 'Groq' or 'OpenAI'.")
    
    if allow_search:
        tools = [search_tools]
    else:
        tools = []
    
    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=system_prompt
    )
    state = {"messages": [HumanMessage(content=query)]}
    response = agent.invoke(state)
    message = response.get("messages")
    ai_messages = [msg.content for msg in message if isinstance(msg, AIMessage)]
    print(ai_messages[-1])
    return ai_messages[-1]