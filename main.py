import os
import requests
import streamlit as st
from dotenv import load_dotenv
import asyncio
import re

# Gemini agent tools and runner
from agents import Agent, AsyncOpenAI, OpenAIChatCompletionsModel, function_tool, set_tracing_disabled, Runner

# Setup
set_tracing_disabled(disabled=True)
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

# Gemini client using OpenAI-style adapter
client = AsyncOpenAI(
    api_key=API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai"
)

model = OpenAIChatCompletionsModel(
    openai_client=client,
    model="gemini-1.5-flash"
)

# === Tool: Real-time product search with optional price filters ===
@function_tool
def search_product(product: str) -> list:
    """
    Searches for products using the Fake Store API with optional price filter.
    Example: 'phones under $100' or 'bags above $50'
    """
    try:
        url = "https://fakestoreapi.com/products"
        response = requests.get(url)
        items = response.json()

        # Price filter
        under = re.search(r'under\s*\$?(\d+)', product.lower())
        above = re.search(r'above\s*\$?(\d+)', product.lower())
        keyword = re.sub(r'(under|above)\s*\$?\d+', '', product.lower()).strip()

        filtered = []
        for item in items:
            title = item['title'].lower()
            price = item['price']

            if keyword in title:
                if under and price >= float(under.group(1)):
                    continue
                if above and price <= float(above.group(1)):
                    continue
                filtered.append({
                    "title": item["title"],
                    "price": item["price"],
                    "image": item["image"]
                })

        return filtered[:6] if filtered else [{"title": f"No matching products found for '{product}'.", "price": "", "image": ""}]

    except Exception as e:
        return [{"title": f"Error occurred: {str(e)}", "price": "", "image": ""}]

# === Agent ===
agent = Agent(
    name="ShoppingBot",
    instructions="You are a shopping assistant. Use tools to fetch products with images and prices.",
    model=model,
    tools=[search_product]
)

# === Streamlit UI ===
st.set_page_config(page_title="🛍️ AI Shopping Assistant", layout="centered")
st.title("🛒 Smart Shopping Assistant")
st.markdown("Try: `Show me laptops under $500` or `t-shirts above $20`")

query = st.text_input("What are you looking for?")

# === Call agent ===
if query:
    with st.spinner("Fetching products..."):
        try:
            asyncio.get_event_loop()
        except RuntimeError:
            asyncio.set_event_loop(asyncio.new_event_loop())

        result = Runner.run_sync(
            starting_agent=agent,
            input=query
        )

        st.subheader("Search Results:")

        try:
            results = result.final_output
            if isinstance(results, str):
                st.warning(results)
            elif isinstance(results, list):
                for item in results:
                    st.image(item["image"], width=200)
                    st.markdown(f"**{item['title']}**")
                    if item["price"]:
                        st.markdown(f"💲 Price: ${item['price']}")
                    st.markdown("---")
            else:
                st.error("Unexpected response format.")
        except Exception as e:
            st.error(f"Error showing results: {str(e)}")
