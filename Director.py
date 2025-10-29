from operator import add
from os import system
from typing import TypedDict, Annotated
from langchain_mcp_adapters.client import MultiServerMCPClient
import asyncio

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
import pandas as pd
import os

from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage
from numpy.ma.core import squeeze

# from minimind.scripts.web_demo import system_prompt

# 直接定义 API Key（或使用环境变量）
api_key = "youself api key"

# 初始化通义千问模型
llm = ChatTongyi(
    model="qwen-plus",
    api_key=api_key,
)

# 定义状态结构
class State(TypedDict):
    messages: Annotated[list[AnyMessage], add]
    type: str

nodes = ["supervisor", "travel", "joke", "couplet", "other"]

# ---------------- 节点定义 ----------------
def supervisor_node(state: State):
    print(">>> supervisor_node")
    prompt_text = """你是一个专业的客服助手，负责对用户问题进行分类，并将任务分给其他的agent执行。
    如果用户的问题是和旅游路线相关的，那就返回 travel。
    如果用户的问题是希望讲一个笑话，那就返回 joke。
    如果用户的问题是希望对一个对联，那就返回 couplet。
    如果是其他问题，返回 other。
    除了这几个选项外，不要返回其他任何内容。
    """

    prompts = [
        {"role": "system", "content": prompt_text},
        {"role": "user", "content": state["messages"][0].content},
    ]

    if "type" in state:

        print("已经获得智能体处理结果！")
        return {"type": END}
    response = llm.invoke(prompts)
    typeRes = response.content

    if typeRes in nodes:
        return {"type": typeRes}
    else:
        return ValueError("type is not in (travel,joke,couplet,other)")

    print(f"分类结果: {typeRes}")


def other_node(state: State):
    print(">>> other_node")
    return {"messages": [AIMessage(content="我暂时无法回答这个问题。")], "type": "other"}



def travel_node(state: State):
    print(">>> travel_node")

    prompt_text = """你是一个专业的旅行规划助手，根据用户的问题，生成一个旅游路线规划。请用中文回答，并返回一个不超过100字的回答。"""
    prompts = [
        {"role": "system", "content": prompt_text},
        {"role": "user", "content": state["messages"][0].content},
    ]

    async def run_async():
        client = MultiServerMCPClient(
            {
                "amap-maps": {
                    "command": "npx",
                    "args": ["-y", "@amap/amap-maps-mcp-server"],
                    "env": {
                        "AMAP_MAPS_API_KEY": "youself api key",
                    },
                    "transport": "stdio",
                }
            }
        )

        tools = await client.get_tools()
        agent = create_agent(model=llm, tools=tools)
        response = await agent.ainvoke({"messages": prompts})

        # 从 response["messages"] 中找到最后的 AIMessage
        ai_text = ""
        if isinstance(response, dict) and "messages" in response:
            for msg in reversed(response["messages"]):
                if getattr(msg, "content", None):
                    ai_text = msg.content
                    break

        return ai_text

    result = asyncio.run(run_async())
    print(f"[travel_node result] {result}")

    # 返回 AIMessage，content 一定是字符串
    return {"messages": [AIMessage(content=result)], "type": "travel"}


def joke_node(state: State):
    print(">>> joke_node")
    prompt_tex ="你是一个笑话大师，根据用户的问题，写一个不超过100个字符的笑话。"
    prompts = [
        {"role": "system", "content": prompt_tex},
        {"role": "user", "content": state["messages"][0].content},
    ]
    response = llm.invoke(prompts)

    print(response.content)

    return {"messages": [HumanMessage(content=response.content)], "type": "joke"}

def couplet_node(state: State):
    print(">>> couplet_node")

    # === 1. 读取 CSV 文件 ===
    if not os.path.exists("test.csv"):
        raise FileNotFoundError("未找到文件 couplet.csv，请确保文件在当前目录下。")

    # 每行都是一副完整的对联
    with open("test.csv", "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]

    # === 2. 创建嵌入和向量数据库 ===
    embeddings = OpenAIEmbeddings(
        model="deepseek-embedding-v1",  # DeepSeek 的嵌入模型
        openai_api_base="https://api.deepseek.com/v1",  # DeepSeek API 地址
        openai_api_key="youself api key"  # 替换为你的 Key
    )

    vectordb = Chroma.from_texts(
        texts=lines,
        embedding=embeddings,
        collection_name="couplet_lines"
    )
    query = state["messages"][0].content.strip()
    print(f"上联：{query}")

    # === 4. 相似对联检索 ===
    docs = vectordb.similarity_search(query, k=5)
    context = "\n".join([d.page_content for d in docs])

    prompt_tex = """你是一位对联大师。以下是一些参考对联：

                    {context}
                    
                    现在请为上联：
                    {query}
                    
                    创作一个下联，要求：
                    - 对仗工整、意境协调；
                    - 不超过15个字；
                    - 只输出下联一句。
                """
    prompts = [
        {"role": "system", "content": prompt_tex},
        {"role": "user", "content": state["messages"][0].content},
    ]
    response = llm.invoke(prompts)

    return {"messages": [HumanMessage(content=response.content)], "type": "couplet"}

# ---------------- 路由函数 ----------------
def routing_func(state: State):
    t = state["type"]
    if t == "travel":
        return "travel_node"
    elif t == "joke":
        return "joke_node"
    elif t == "couplet":
        return "couplet_node"
    elif t == END:
        return END
    else:
        return "other_node"

# ---------------- 构建图 ----------------
builder = StateGraph(State)
builder.add_node("supervisor_node", supervisor_node)
builder.add_node("travel_node", travel_node)
builder.add_node("joke_node", joke_node)
builder.add_node("couplet_node", couplet_node)
builder.add_node("other_node", other_node)

builder.add_edge(START, "supervisor_node")
builder.add_conditional_edges(
    "supervisor_node", routing_func,
    ["travel_node", "joke_node", "couplet_node", "other_node", END]
)
builder.add_edge("travel_node", "supervisor_node")
builder.add_edge("couplet_node", "supervisor_node")
builder.add_edge("joke_node", "supervisor_node")
builder.add_edge("other_node", "supervisor_node")

# ---------------- 启动执行 ----------------
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

if __name__ == "__main__":
    config = {
        "configurable": {
            "thread_id": "1"
        }
    }

    for chunk in graph.stream(
        {"messages": [HumanMessage(content="请给我讲一个关于郭德纲的笑话")]},
        config,
        stream_mode="custom"):
        print(chunk)

    # for chunk in graph.stream(
    #     {"messages": [HumanMessage(content="给我规划一条从山东菏泽到济南的驾车路线")]},
    #     config,
    #     stream_mode="custom"):
    #     print(chunk)
    #

    # for chunk in graph.stream(
    #     {"messages": [HumanMessage(content="请对下联：春风得意马蹄疾，一日看尽长安花。")]},
    #     config,
    #     stream_mode="custom"):
    #     print(chunk)
    # res = graph.invoke({"messages": ["今天天气怎么样"]},
    #                    config,
    #                    stream_mode="values")
    #
    # print(res["messages"][-1].content)
