import random

from sqlalchemy.testing.plugin.plugin_base import config
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage
from Director import graph
import gradio as gr

def process_input(text):
    config = {
        "configurable":{
            "thread_id":random.randint(1,10000)
        }
    }

    result = graph.invoke({"messages": [HumanMessage(content=text)]}, config)
    return result["messages"][-1].content

with gr.Blocks() as demo:
    gr.Markdown("LangGraph Mututil-Agent")
    with gr.Row():
        with gr.Column():
            gr.Markdown("可以问路线规划，对对联，讲笑话，快来试试吧。")
            inputs_text = gr.Textbox(label="问题",placeholder="请输入你的问题",value="讲一个郭德纲的笑话")
            btn_start = gr.Button("Start",variant="primary")
        with gr.Column():
            output_text = gr.Textbox(label="Output")

    btn_start.click(process_input,inputs=[inputs_text],outputs=[output_text])

demo.launch()

    # query="请给我讲一个关于郭德纲的笑话"
    # res = graph.invoke({"messages":["今天天气怎么样"]}
    #                    ,config
    #                    ,stream_mode="values")
    # print(res["messages"][-1].content)