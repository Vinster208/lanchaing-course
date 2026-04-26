


import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from tavily import TavilyClient

load_dotenv()

tavily = TavilyClient()
# THIS IS OUR CUSTOM SEARCH TOOL 
@tool
def search(query: str) -> str:
    """
    Search the internet for up-to-date information.  

    Args:
        query: The search query

    Returns:
        Relevant search results
    """
    print(f"Searching for {query}")
    return tavily.search(query=query)


llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

tools = [search]
agent = create_agent(model=llm, tools=tools)

def main():
    print("Hello from langchain-course!")
    result = agent.invoke({
        "messages": [HumanMessage(content="search for 3 job postings for ai engineer with COMPANY NAMES in linkedin in india and tell me their job description as well.")]
    })
    print(result["messages"][-1].content)

if __name__ == "__main__":
    main()