# 广东广电网络 · 智慧家庭 RAG 问答库

面向 **广东广电网络 AI 技术工程师（应用开发岗）** 面试的演示项目：
用广东广电官网公开资料 + 友商智能家居手册，做一个**带出处、能拒答**的智慧家庭问答库。

**GitHub**：https://github.com/DarlingDowlin/gd-smart-home-rag

![界面预览](docs/screenshot-home.png)

仓库里没有包含依赖和模型，所以新电脑第一次运行要先安装依赖；第一次启动还会自动下载模型（约 370MB）。<br>
Power Shell：<br>
git clone https://github.com/DarlingDowlin/gd-smart-home-rag.git<br>
cd gd-smart-home-rag<br>
python -m pip install -r requirements.txt<br>
#可选：复制一份 .env，填 api key<br>
copy .env.example .env<br>
notepad .env<br>
python app/server.py --port 8000<br>



## 项目文档

- [项目零基础讲解与 AI 工程师面试手册](docs/项目零基础讲解与AI工程师面试手册.md)：零基础项目讲解 + 岗位通用概念问答
- [面试同步文档](docs/广东广电智慧家庭RAG面试同步文档.md)：完整步骤详解 + 面试追问
- [简历项目描述](docs/简历项目描述.md)
- 评测报告：[检索评测](eval/REPORT.md) / [生成评测](eval/REPORT_GEN.md)
