yarn install
yarn dev

````

服务默认运行在 `http://localhost:3000`。

## API

### POST /embed

调用 SiliconFlow BAAI/bge-m3 模型生成文本向量，并存入 `data.json`。

```json
// Request
{ "text": "Hello world" }

// Response
{
  "id": "crypto-random-uuid",
  "embedding": [0.12, -0.34, ...],  // 1024 维向量
  "model": "BAAI/bge-m3",
  "usage": { "total_tokens": 2 }
}
````

### POST /search

将搜索文本向量化，与 `data.json` 中的向量进行余弦相似度匹配，返回 `similarity >= threshold` 的结果。

| 参数        | 类型   | 必填 | 默认值 | 说明            |
| ----------- | ------ | ---- | ------ | --------------- |
| `text`      | string | 是   | —      | 搜索文本        |
| `threshold` | number | 否   | 0.7    | 相似度阈值，0~1 |

```json
// Request
{ "text": "搜索文本", "threshold": 0.7 }

// Response
{
  "results": [
    {
      "id": "uuid",
      "similarity": 0.9521,
      "payload": { "content": "匹配到的原始文本" }
    }
  ],
  "total": 3
}
```

## 环境变量

复制 `.env` 文件，将 `SILICONFLOW_API_KEY` 改为你的真实 API Key。

```
SILICONFLOW_API_KEY=your_siliconflow_api_key_here
```
