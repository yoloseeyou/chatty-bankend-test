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

## 环境变量

复制 `.env` 文件，将 `SILICONFLOW_API_KEY` 改为你的真实 API Key。

```
SILICONFLOW_API_KEY=your_siliconflow_api_key_here
```
