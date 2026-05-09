# 慢病食养智能体提交版

这是作业提交用精简版本，只保留后端运行必需代码、任务二评测脚本、结构化/非结构化数据和运行缓存。

## 目录

```text
app/                         后端服务与智能体代码
scripts/                     构建缓存、检查接口、任务二评测脚本
data/runtime/artifact_cache  结构化数据、PDF证据、图谱缓存
data/runtime/vector_cache    菜品和证据向量缓存
慢病食养知识图谱构建可用数据/  原始 Excel/PDF 数据
测试数据与评测说明—任务二/      任务二测试数据和参考依据
requirements.txt
.env.example
```

## 运行环境

建议使用 Python 3.11 或 3.12。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 配置 .env

方式一：从模板创建。

```bash
cp .env.example .env
```

然后编辑 `.env`，至少填好这些值：

```text
LLM_BASE_URL=LLM服务地址
LLM_API_KEY=你的聊天模型 API Key
LLM_CHAT_MODEL=你的聊天模型名称
LLM_EMBED_BASE_URL=你的 embedding 模型 OpenAI-compatible 地址
LLM_EMBED_API_KEY=你的 embedding API Key
LLM_EMBED_MODEL=你的 embedding 模型名称
LLM_EMBED_DIM=4096
```

推荐使用deepseek-v4-flash，deepseek-v4-pro等其他模型没有经过测试，可能会因为thinking、temperature等设置出一点点小问题

实验使用的embedding模型是Qwen3-embedding-8B，维度4096，如果更换模型或更换维度，需要参考readme的最后进行重建缓存

方式二：如果项目根目录已有可用 `.env`，在 `submission/` 目录下执行：

```bash
cp ../.env .env
```

复制后检查这些路径仍保持相对当前目录：

```text
DATA_ROOT=慢病食养知识图谱构建可用数据
RUNTIME_DIR=data/runtime
VECTOR_CACHE_DIR=data/runtime/vector_cache
ARTIFACT_CACHE_DIR=data/runtime/artifact_cache
GRAPH_BACKEND=memory
```

## 启动服务

```bash
uvicorn app.main:app --host 127.0.0.1 --port 9000
```

健康检查：

```bash
curl http://127.0.0.1:9000/health
```

## 生成膳食计划

```bash
curl -X POST http://127.0.0.1:9000/v1/plan/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "patient": {
      "patient_id": "demo-001",
      "age": 62,
      "sex": "女",
      "diseases": ["糖尿病", "高血压", "肥胖症"],
      "symptoms": ["口渴", "多尿", "头晕"],
      "allergies": ["花生"],
      "vital_signs": {
        "height_cm": 160,
        "weight_kg": 75,
        "bmi": 29.3,
        "systolic_bp": 155,
        "diastolic_bp": 98,
        "fasting_glucose": 8.5
      },
      "preferences": {
        "disliked_ingredients": ["苦瓜", "羊肉"]
      }
    },
    "days": 7
  }'
```

## 运行任务二评测

服务启动后，另开一个终端：

```bash
source .venv/bin/activate
python scripts/evaluate_task2_api.py --base-url http://127.0.0.1:9000 --days 7 --concurrency 1
```

评测报告会写入：

```text
data/runtime/task2_api_eval/
```

## 可选：重建缓存

提交的文件已包含当前缓存。只有更换 embedding 模型、数据文件或强制重建时才需要执行：

```bash
python scripts/build_artifact_cache.py --force
python scripts/build_vector_cache.py --force
```
