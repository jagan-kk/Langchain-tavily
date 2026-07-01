from langchain.agents import create_agent
from dotenv import load_dotenv
from langchain.tools import tool
from tavily import TavilyClient as Tavily
from datetime import datetime

import os
load_dotenv()

os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")

@tool
def tavily_search(query:str)->str:
        """Search the web using Tavily."""

        tavily = Tavily()
        result = tavily.search(
        query=query,
        search_depth="advanced",
        max_results=3,
        )
        return "\n\n".join(
        f"{r['title']}\n{r['content']}"
        for r in result["results"])

agent = create_agent(
    model="google_genai:gemini-2.5-flash-lite",
    tools=[tavily_search],
    system_prompt="""You are a helpful assistant
                    For any question involving:
                    - current date
                    - current time
                    - time in a city or timezone
                    - today's events
                    - current news

                    ALWAYS call the appropriate tool before answering.

                    Never guess current information.""",
                    )

result=agent.invoke({
    "messages":[{"role":"user","content":"whats the time now in new york "}]
})
print(result["messages"][-1].content)