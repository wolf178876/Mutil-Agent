# Multi-Agent LangGraph Project

这是一个多智能体系统，可以实现以下功能：
- 笑话生成
- 对联创作
- 旅游路线规划

## 功能说明
- 系统通过 `supervisor_node` 对用户输入进行分类，然后交给对应节点处理。
- 使用 LangGraph 构建状态机，支持循环调用。
- Gradio 前端提供交互界面。

## 安装依赖
```bash
pip install -r requirements.txt


## 配置 API Key

请在 config.py 或 .env 中配置：

OPENAI_API_KEY (通义千问)

DEEPSEEK_API_KEY (对联向量检索)

AMAP_MAPS_API_KEY (高德地图 MCP)

运行
python DirectorServer.py
打开浏览器访问 Gradio 界面，输入问题即可。
