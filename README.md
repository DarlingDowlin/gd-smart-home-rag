# 广东广电网络 · 智慧家庭 RAG 问答库

面向 **广东广电网络 AI 技术工程师（应用开发岗）** 面试的演示项目：
用广东广电官网公开资料 + 友商智能家居手册，做一个**带出处、能拒答**的智慧家庭问答库。

**GitHub**：https://github.com/DarlingDowlin/gd-smart-home-rag

![界面预览](docs/screenshot-home.png)

初次部署需(Power Shell)：
git clone https://github.com/DarlingDowlin/gd-smart-home-rag.git<br>
cd gd-smart-home-rag<br>
python -m pip install -r requirements.txt<br>
# 可选：复制一份 .env，填 DeepSeek key
copy .env.example .env<br>
notepad .env<br>
python app/server.py --port 8000<br>


