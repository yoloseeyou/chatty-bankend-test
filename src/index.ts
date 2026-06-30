import 'dotenv/config'
import { Hono } from 'hono'
import { serve } from '@hono/node-server'
import { randomUUID } from 'node:crypto'
import { readFileSync, writeFileSync, existsSync } from 'node:fs'
import { join } from 'node:path'

// ── 类型定义 ──────────────────────────────────────────

/** data.json 中每条记录的结构 */
interface VectorRecord {
  id: string
  vector: number[]
  payload: {
    content: string
  }
}

/** 客户端请求体 */
interface EmbedRequest {
  text: string
}

/** SiliconFlow Embedding API 响应 */
interface SFEmbedResponse {
  object: string
  data: Array<{
    object: string
    embedding: number[]
    index: number
  }>
  model: string
  usage: {
    prompt_tokens: number
    total_tokens: number
  }
}

/** 本服务返回给客户端的响应 */
interface EmbedResponse {
  id: string
  embedding: number[]
  model: string
  usage: {
    total_tokens: number
  }
}

/** 错误响应 */
interface ErrorResponse {
  error: string
}

// ── 常量 ──────────────────────────────────────────────

const SF_API_BASE = 'https://api.siliconflow.cn/v1/embeddings'
const SF_MODEL = 'BAAI/bge-m3'
const DATA_FILE = join(import.meta.dirname, '..', 'data.json')

// ── data.json 工具函数 ────────────────────────────────

function readDataFile(): VectorRecord[] {
  if (!existsSync(DATA_FILE)) {
    writeFileSync(DATA_FILE, '[]', 'utf-8')
    return []
  }
  const raw = readFileSync(DATA_FILE, 'utf-8')
  try {
    return JSON.parse(raw) as VectorRecord[]
  } catch {
    return []
  }
}

function appendToDataFile(record: VectorRecord): void {
  const data = readDataFile()
  data.push(record)
  writeFileSync(DATA_FILE, JSON.stringify(data, null, 2), 'utf-8')
}

// ── 应用初始化 ────────────────────────────────────────

const app = new Hono()

// ── 路由 ──────────────────────────────────────────────

/** 健康检查 */
app.get('/', (c) => {
  return c.text('Hello Hono!')
})

/**
 * POST /embed
 * 接收文本，调用 SiliconFlow BAAI/bge-m3 模型，返回 1024 维向量，
 * 并将结果追加存入 data.json
 *
 * Request:  { "text": "用户输入的文字" }
 * Response: { "id": "...", "embedding": [...], "model": "BAAI/bge-m3", "usage": { "total_tokens": N } }
 */
app.post('/embed', async (c) => {
  // ── 1. 解析并校验请求参数 ──
  let body: EmbedRequest
  try {
    body = await c.req.json<EmbedRequest>()
  } catch {
    return c.json({ error: 'Invalid JSON body' } satisfies ErrorResponse, 400)
  }

  const { text } = body
  if (!text || typeof text !== 'string' || text.trim().length === 0) {
    return c.json({ error: "Missing or invalid 'text' field" } satisfies ErrorResponse, 400)
  }

  // ── 2. 检查 API Key ──
  const apiKey = process.env.SILICONFLOW_API_KEY
  if (!apiKey) {
    console.error('SILICONFLOW_API_KEY environment variable is not set')
    return c.json({ error: 'SILICONFLOW_API_KEY not configured' } satisfies ErrorResponse, 500)
  }

  // ── 3. 调用 SiliconFlow Embedding API ──
  let sfResponse: Response
  try {
    sfResponse = await fetch(SF_API_BASE, {
      method: 'POST',
      headers: {
        'Authorization': `Bearer ${apiKey}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        model: SF_MODEL,
        input: text.trim(),
      }),
    })
  } catch (err) {
    console.error('Network error calling SiliconFlow:', err)
    return c.json({ error: 'Failed to fetch embedding' } satisfies ErrorResponse, 502)
  }

  // ── 4. 处理 API 错误响应 ──
  if (!sfResponse.ok) {
    const errorBody = await sfResponse.text().catch(() => 'Unknown error')
    console.error(`SiliconFlow API error ${sfResponse.status}:`, errorBody)

    if (sfResponse.status === 401 || sfResponse.status === 403) {
      return c.json({ error: 'Invalid API Key' } satisfies ErrorResponse, 502)
    }

    return c.json({
      error: `SiliconFlow API error: ${sfResponse.status}`,
    } satisfies ErrorResponse, 502)
  }

  // ── 5. 解析成功响应 ──
  let data: SFEmbedResponse
  try {
    data = await sfResponse.json() as SFEmbedResponse
  } catch (err) {
    console.error('Failed to parse SiliconFlow response:', err)
    return c.json({ error: 'Failed to parse embedding response' } satisfies ErrorResponse, 502)
  }

  if (!data.data || data.data.length === 0 || !data.data[0].embedding) {
    return c.json({ error: 'Empty embedding returned from API' } satisfies ErrorResponse, 502)
  }

  const vector = data.data[0].embedding

  // ── 6. 存入 data.json ──
  const id = randomUUID()
  const record: VectorRecord = {
    id,
    vector,
    payload: {
      content: text.trim(),
    },
  }

  try {
    appendToDataFile(record)
    console.log(`Embedding saved to data.json with id: ${id}`)
  } catch (err) {
    console.error('Failed to write data.json:', err)
    // 写入失败不阻断响应，仍返回向量数据
  }

  // ── 7. 返回向量 ──
  return c.json({
    id,
    embedding: vector,
    model: data.model,
    usage: {
      total_tokens: data.usage.total_tokens,
    },
  } satisfies EmbedResponse)
})

// ── 启动服务 ──────────────────────────────────────────

const port = Number(process.env.PORT) || 3000

serve({ fetch: app.fetch, port }, (info) => {
  console.log(`Server running at http://localhost:${info.port}`)
})

export default app
