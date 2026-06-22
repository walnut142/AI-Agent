# 数据处理自动化 AI Agent — 完整使用文档

## 目录
1. [快速开始](#1-快速开始)
2. [功能详解](#2-功能详解)
3. [界面操作指南](#3-界面操作指南)
4. [数据库连接](#4-数据库连接)
5. [工具链模式](#5-工具链模式)
6. [异常检测](#6-异常检测)
7. [RAG 知识库](#7-rag-知识库)
8. [导出下载](#8-导出下载)
9. [多用户权限](#9-多用户权限)
10. [缓存机制](#10-缓存机制)
11. [部署指南](#11-部署指南)
12. [项目架构](#12-项目架构)
13. [常见问题](#13-常见问题)

---

## 1. 快速开始

### 1.1 环境要求
- Python 3.10+
- DeepSeek API Key（在 https://platform.deepseek.com 免费注册获取）

### 1.2 安装

```bash
# 克隆或下载项目
cd data_agent

# 安装全部依赖
pip install -r requirements.txt
```

### 1.3 配置 API Key（二选一）

**方式A：环境变量文件（推荐）**
```bash
cp .env.example .env
# 编辑 .env，填入：
# DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx
```

**方式B：网页界面输入**
启动后在左侧"配置"区域直接输入 API Key。

### 1.4 启动

```bash
streamlit run app.py
```
浏览器自动打开 http://localhost:8501

### 1.5 首次使用流程

1. 输入 DeepSeek API Key
2. 上传 CSV 或 Excel 数据文件（或连接数据库）
3. 系统自动执行异常检测并展示结果
4. 在聊天框输入自然语言指令，例如：
   - "剔除所有空值行"
   - "筛选销售额大于1000的数据"
   - "按部门分组计算平均薪资，画柱状图"
   - "计算数值列的相关性矩阵，生成热力图"
5. 查看处理结果：数据表格 + 图表 + 分析报告
6. 点击"一键打包下载"导出全部结果

---

## 2. 功能详解

### 2.1 核心处理流程

```
用户输入 → RAG检索参考代码 → LLM生成代码
    → AST安全审计 → 关键词过滤 → 沙箱执行
    → 失败自动纠错(最多3次) → 生成分析报告 → 返回结果
```

### 2.2 支持的操作类型

| 类型 | 示例指令 |
|------|---------|
| 数据清洗 | "剔除空值"、"删除重复行"、"去除首尾空格" |
| 数据筛选 | "筛选销售额>1000的记录"、"筛选2024年Q1的数据" |
| 统计分析 | "计算各列统计信息"、"相关性矩阵"、"分组聚合" |
| 可视化 | "画销售额柱状图"、"画趋势折线图"、"画饼图" |
| 数据转换 | "日期列转datetime"、"独热编码"、"创建新列" |
| 综合分析 | "全面分析数据质量"、"生成完整分析报告" |

---

## 3. 界面操作指南

### 3.1 侧边栏（左侧）

| 区域 | 功能 |
|------|------|
| 用户信息 | 显示当前登录用户和角色，支持登出 |
| 配置 | 输入API Key，切换工具链模式 |
| 上传数据 | 上传CSV/Excel，自动预览和异常检测 |
| 数据库连接 | 连接MySQL/PostgreSQL，选择表加载数据 |
| 异常检测 | 手动触发重新检测，显示异常指标 |
| RAG 知识库 | 查看知识条目数量，添加自定义条目 |
| 缓存状态 | 查看内存/磁盘缓存条数，清空缓存 |
| 会话管理 | 新建会话、清空聊天、查看历史会话 |

### 3.2 主区域

- **聊天框**：输入自然语言指令，按回车发送
- **消息气泡**：显示代码、数据表格、图表、分析报告
- **异常检测面板**：展示检测结果指标和明细表
- **导出下载区**：CSV单独下载 / 报告MD下载 / ZIP一键打包
- **快速指令**：常用操作一键触发（剔除空值、数据概览、相关性热力图、综合报告）

### 3.3 工具链模式

在侧边栏开启"工具链模式"后，Agent会自动规划任务步骤：

- 复杂任务自动拆解为多步（异常检测 → 数据库查询 → 多表JOIN → 绘图）
- 每步选择最合适的工具执行
- 显示完整执行过程（思考、选择、结果、耗时）
- 适合复杂多步骤分析任务

关闭时为普通模式：直接生成代码执行，适合简单指令。

---

## 4. 数据库连接

### 4.1 支持的数据库
- **MySQL**：需要安装 pymysql（已在 requirements.txt 中）
- **PostgreSQL**：需要安装 psycopg2-binary（已在 requirements.txt 中）

### 4.2 连接步骤

1. 在侧边栏展开"连接数据库"
2. 选择数据库类型（MySQL / PostgreSQL）
3. 填写连接信息：
   - 主机地址（默认 localhost）
   - 端口（MySQL默认3306，PostgreSQL默认5432）
   - 用户名、密码、数据库名
4. 点击"连接并加载"
5. 连接成功后，在下拉框中选择要加载的表
6. 点击"加载表数据"将表数据加载到Agent中

### 4.3 使用示例

连接成功后，可直接用自然语言操作数据库数据：
```
筛选2024年的订单数据，按产品分类汇总销售额，画柱状图
```

### 4.4 安全说明
- 数据库密码不会保存到对话历史
- 所有SQL操作在沙箱中执行
- 只支持 SELECT 查询（安全沙箱会拦截 DROP/DELETE 等）

---

## 5. 工具链模式

### 5.1 什么是工具链模式

工具链模式基于 ReAct（Reasoning + Acting）架构，Agent自动选择并执行以下工具：

| 工具 | 功能 |
|------|------|
| `execute_pandas_code` | 执行pandas/plotly代码 |
| `run_anomaly_detection` | 数据异常检测 |
| `query_database` | 数据库查询 |
| `join_tables` | 多表关联JOIN |
| `generate_chart` | 生成交互式图表 |
| `task_complete` | 标记任务完成 |

### 5.2 使用示例

开启工具链模式后输入：
```
从数据库加载订单表和客户表，关联分析2024年Q1的销售情况，检测异常订单，生成可视化报告
```

Agent自动执行：
1. Step 1：查询订单表（query_database）
2. Step 2：查询客户表（query_database）
3. Step 3：按客户ID关联（join_tables）
4. Step 4：筛选Q1数据（execute_pandas_code）
5. Step 5：异常检测（run_anomaly_detection）
6. Step 6：生成图表（generate_chart）
7. Step 7：总结报告（task_complete）

---

## 6. 异常检测

### 6.1 自动触发

上传数据后，系统自动执行异常检测，无需手动操作。

### 6.2 检测项目

| 检测类型 | 方法 | 说明 |
|---------|------|------|
| 缺失值 | 列级/行级缺失率 | 高缺失率列标记为高严重度 |
| 离群点 | IQR + Z-Score双重交集 | 两种方法都认为异常才标记 |
| 重复行 | 完全重复检测 | 标记所有重复记录 |
| 格式异常 | 数值/文本混入、分类变体 | 检测空格变体等格式问题 |
| 低频类别 | 出现率<1% | 检测疑似拼写错误的类别 |

### 6.3 修复建议

每个异常都附带具体的修复代码建议，例如：
```
列 'salary' 检测到 12 个离群点 (范围: [4000, 16000])
建议: df['salary'] = df['salary'].clip(4000, 16000)
```

可直接将建议告诉Agent执行。

### 6.4 AI解读报告

系统会让LLM对异常检测结果生成解读报告，包含：
- 最严重的数据质量问题
- 异常可能的原因
- 推荐的修复优先级

---

## 7. RAG 知识库

### 7.1 工作原理

```
用户指令 → TF-IDF向量化 → 余弦相似度匹配知识库条目 → 注入LLM prompt
```

### 7.2 内置知识条目

系统内置18条常用数据分析代码模板，覆盖6大类：

| 分类 | 示例 |
|------|------|
| 数据清洗 | 删除空值、填充缺失值、删除重复行、清理空格 |
| 数据筛选 | 条件筛选、日期范围筛选 |
| 分组聚合 | groupby平均值、多维聚合、时间序列resample、透视表 |
| 统计分析 | 相关性矩阵热力图、描述性统计 |
| 可视化 | 柱状图、折线图、饼图、散点图+分布图 |
| 数据转换 | 日期转换、新列创建、独热编码 |

### 7.3 添加自定义条目

在侧边栏"RAG 知识库"区域：
1. 输入任务描述（例如："将分类变量转为哑变量"）
2. 输入参考代码（例如：`pd.get_dummies(df, columns=['category'])`）
3. 输入标签（逗号分隔，例如："编码, 分类, dummy"）
4. 点击"添加"

条目持久化保存到 `knowledge_base/custom_entries.json`，重启后依然有效。

---

## 8. 导出下载

### 8.1 三种下载方式

| 按钮 | 内容 | 格式 |
|------|------|------|
| 下载 CSV | 当前处理后的数据 | CSV (utf-8-sig，Excel直接打开不乱码) |
| 下载报告 (MD) | 最新一份分析报告 | Markdown |
| 一键打包 (ZIP) | 全部内容 | ZIP压缩包 |

### 8.2 ZIP包结构

```
data_agent_export_20260621_134500.zip
├── data/
│   ├── cleaned_20260621.csv        # 清洗后数据CSV
│   └── cleaned_20260621.xlsx       # Excel版本（含统计摘要Sheet）
├── charts/
│   ├── chart_001.png               # 图表PNG（150DPI）
│   └── chart_002.png
├── reports/
│   ├── report.md                   # Markdown报告
│   └── report.html                 # HTML报告（带CSS样式，浏览器直接打开）
├── history/
│   └── chat_history.json           # 完整对话记录
└── summary.txt                     # 打包清单说明
```

---

## 9. 多用户权限

### 9.1 角色权限矩阵

| 操作 | admin | analyst | viewer |
|------|:-----:|:-------:|:------:|
| 上传数据 | ✅ | ✅ | ❌ |
| 执行代码 | ✅ | ✅ | ❌ |
| 导出下载 | ✅ | ✅ | ✅ |
| 管理用户 | ✅ | ❌ | ❌ |
| 查看所有数据 | ✅ | ❌ | ❌ |

### 9.2 默认管理员

首次启动自动创建：
- 用户名：`admin`
- 密码：`admin123`（可通过环境变量 `ADMIN_PASSWORD` 修改）

### 9.3 数据隔离

每个用户有独立数据目录：
```
user_data/
├── admin/
│   ├── uploads/
│   ├── exports/
│   └── history/
├── analyst1/
│   ├── uploads/
│   ├── exports/
│   └── history/
└── viewer1/
    └── ...
```

### 9.4 禁用认证

如不需要多用户功能，删除 `users.json` 文件即可跳过登录页面。

---

## 10. 缓存机制

### 10.1 缓存策略

```
缓存键 = SHA256(用户指令 + 数据schema指纹)
数据schema指纹 = MD5(列名+列类型+行数)
```

### 10.2 生效条件

- 相同指令 + 相同数据结构 → 命中缓存（跳过LLM调用）
- 指令变化 → 未命中（重新调用LLM）
- 数据schema变化（列名/列数/行数改变）→ 未命中
- 缓存超过1小时 → 自动过期

### 10.3 管理缓存

- 侧边栏显示当前缓存条数
- 点击"清空缓存"一键清除内存和磁盘缓存
- 缓存文件存储在 `.cache/` 目录

---

## 11. 部署指南

### 11.1 本地开发

```bash
streamlit run app.py
# 访问 http://localhost:8501
```

### 11.2 局域网访问

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
# 同一网络的设备通过 http://<你的IP>:8501 访问
```

### 11.3 Streamlit Cloud 部署

1. 将代码推送到 GitHub（确保包含 requirements.txt）
2. 访问 https://share.streamlit.io
3. 连接GitHub仓库，选择 `app.py` 作为入口
4. 在 "Secrets" 中添加环境变量：
   ```
   DEEPSEEK_API_KEY = sk-xxxxxxxx
   ```
5. 部署完成，获得公网URL

### 11.4 Docker 部署

```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address", "0.0.0.0", "--server.headless", "true"]
```

```bash
docker build -t data-agent .
docker run -p 8501:8501 \
  -e DEEPSEEK_API_KEY=sk-xxxxxxxx \
  -e ADMIN_PASSWORD=your_secure_password \
  data-agent
```

---

## 12. 项目架构

### 12.1 模块关系图

```
app.py (Streamlit界面)
  ├── agent.py (LLM交互 + RAG增强 + ReAct工具链)
  │     └── rag_knowledge.py (RAG知识库)
  ├── data_handler.py (处理编排器)
  │     ├── security_sandbox.py (三层安全沙箱)
  │     ├── anomaly_detector.py (异常检测)
  │     └── utils.py (工具函数)
  ├── agent_tools.py (工具定义 + ToolExecutor)
  ├── db_connector.py (MySQL/PostgreSQL连接)
  ├── plotly_charts.py (交互式图表)
  ├── cache_manager.py (代码缓存)
  ├── exporter.py (导出打包)
  ├── auth.py (用户权限)
  ├── history_manager.py (历史对话)
  └── config.py (全局配置)
```

### 12.2 文件清单（27个文件）

```
data_agent/
├── app.py                    # 主界面
├── agent.py                  # AI Agent核心
├── agent_tools.py            # 工具定义与执行器
├── security_sandbox.py       # 三层安全沙箱
├── anomaly_detector.py       # 异常检测
├── rag_knowledge.py          # RAG知识库
├── exporter.py               # 导出打包
├── db_connector.py           # 数据库连接
├── plotly_charts.py          # Plotly图表
├── cache_manager.py          # 代码缓存
├── auth.py                   # 用户权限
├── data_handler.py           # 处理编排
├── sandbox.py                # 原版沙箱（备用）
├── history_manager.py        # 历史对话
├── utils.py                  # 工具函数
├── config.py                 # 全局配置
├── requirements.txt          # 依赖清单
├── pytest.ini                # 测试配置
├── .env.example              # 环境变量模板
├── .github/workflows/ci.yml  # CI/CD配置
└── tests/                    # 测试用例（68个）
    ├── conftest.py
    ├── test_anomaly_detector.py
    ├── test_auth.py
    ├── test_cache.py
    ├── test_exporter.py
    ├── test_rag_knowledge.py
    ├── test_security_sandbox.py
    └── test_utils.py
```

---

## 13. 常见问题

### Q1: 启动后页面空白怎么办？
检查终端是否有报错。常见原因：
- 依赖未安装完整 → 重新运行 `pip install -r requirements.txt`
- 端口被占用 → 指定其他端口 `streamlit run app.py --server.port 8502`

### Q2: CSV上传后中文乱码怎么办？
系统会自动尝试 utf-8、gbk、gb2312、latin1 四种编码。如果仍然乱码，用Excel另存为UTF-8格式的CSV再上传。

### Q3: API调用报错"认证失败"怎么办？
- 检查 API Key 是否正确复制（sk-开头）
- 确认账户余额充足（https://platform.deepseek.com）
- 检查网络是否能访问 api.deepseek.com

### Q4: 安全沙箱拒绝了代码怎么办？
这是正常的安全防护。如果确认代码安全，可以在 `config.py` 的 `BLOCKED_KEYWORDS` 中移除误报的关键词。生产环境建议保持默认配置。

### Q5: 如何切换到其他LLM（如GPT-4）？
修改 `.env` 文件：
```
DEEPSEEK_API_KEY=sk-your-openai-key
DEEPSEEK_BASE_URL=https://api.openai.com/v1
DEEPSEEK_MODEL=gpt-4o
```

### Q6: 工具链模式和普通模式有什么区别？
- **普通模式**：LLM直接生成完整代码 → 一步执行
- **工具链模式**：LLM分步选择工具 → 多步执行（适合复杂任务，但API调用次数更多）

### Q7: 如何运行测试？
```bash
cd data_agent
pip install pytest
DEEPSEEK_API_KEY=test pytest tests/ -v
```

### Q8: 图表不显示怎么办？
- matplotlib图表：确保后端正确（系统已设置为Agg非交互式后端）
- Plotly图表：需要安装plotly（`pip install plotly`）
- 如果图表在历史消息中不显示，这是正常行为（图表对象不持久化到JSON）

### Q9: 数据量很大（>100MB）时性能如何优化？
- 使用数据库连接代替文件上传
- 启用缓存避免重复LLM调用
- 工具链模式下Agent会分步处理，每步只处理需要的数据子集

### Q10: 如何贡献代码或报告Bug？
1. 运行测试确认：`pytest tests/ -v`
2. 提交代码前确保所有测试通过
3. CI/CD会在push到main/develop分支时自动运行测试
