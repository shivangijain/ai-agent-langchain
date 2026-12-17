from langchain_openai import ChatOpenAI
from langchain import hub
from langchain_community.tools.tavily_search import TavilySearchResults
import os
from dotenv import load_dotenv
from langchain.agents import (
    create_react_agent,
    AgentExecutor
)
from langchain.tools import tool
import requests


load_dotenv()
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")



# ==========================================
# LLM
# ==========================================

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# ==========================================
# Prompt
# ==========================================

prompt = hub.pull("hwchase17/react")

# ==========================================
# Search Tool
# ==========================================

search_tool = TavilySearchResults(max_results=2)

# ==========================================
# Custom Weather Tool
# ==========================================

@tool
def weather_tool(city: str) -> str:
    """Fetch current weather information for a given city."""

    if not WEATHERSTACK_API_KEY:
        return "Weatherstack API key is missing."

    url = "https://api.apilayer.net/weatherstack/current"

    params = {
        "access_key": WEATHERSTACK_API_KEY,
        "query": city
    }

    try:
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        result = response.json()

        if "error" in result:
            return f"Weather API error: {result['error']['info']}"

        current = result.get("current")

        if not current:
            return f"Could not fetch weather data for {city}"

        return (
            f"City: {city}\n"
            f"Temperature: {current['temperature']}°C\n"
            f"Weather: {current['weather_descriptions'][0]}\n"
            f"Humidity: {current['humidity']}%"
        )

    except requests.RequestException as e:
        return f"Failed to fetch weather: {str(e)}"


# ==========================================
# Tools
# ==========================================
tools = [search_tool, weather_tool]


# ==========================================
# Create  Agent
# ==========================================

agent = create_react_agent(llm=llm,tools=tools, prompt=prompt)

# ==========================================
# Executor
# ==========================================

agent_executor = AgentExecutor(agent=agent, tools=tools,verbose=True)

# # ==========================================
# # RUN
# # ==========================================

# response = agent_executor.invoke({
#     "input": (
#         "Find the capital of India"
#         "and then find its current weather."
#     )
# })

# print("\n========================")
# print("FINAL OUTPUT")
# print("========================\n")

# print(response["output"])