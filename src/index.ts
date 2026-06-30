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

/** 搜索请求体 */
interface SearchRequest {
  text: string
  threshold?: number  // 0~1，默认 0.7
}

/** 单条搜索结果 */
interface SearchResult {
  id: string
  similarity: number
  payload: {
    content: string
  }
}

/** 搜索响应 */
interface SearchResponse {
  results: SearchResult[]
  total: number
}

/** 错误响应 */
interface ErrorResponse {
  error: string
}

// ── 常量 ──────────────────────────────────────────────

const SF_API_BASE = 'https://api.siliconflow.cn/v1/embeddings'
const SF_MODEL = 'BAAI/bge-m3'
const DATA_FILE = join(import.meta.dirname, '..', 'data.json')

// ── 工具函数 ──────────────────────────────────────────

/** 余弦相似度（0~1），值越大越相似 */
function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length) return 0
  let dot = 0
  let normA = 0
  let normB = 0
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i]
    normA += a[i] * a[i]
    normB += b[i] * b[i]
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB)
  return denom === 0 ? 0 : dot / denom
}

/** 调用 SiliconFlow Embedding API，返回向量 */
async function getEmbedding(text: string, apiKey: string): Promise<number[]> {
  const sfResponse = await fetch(SF_API_BASE, {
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

  if (!sfResponse.ok) {
    const errorBody = await sfResponse.text().catch(() => 'Unknown error')
    console.error(`SiliconFlow API error ${sfResponse.status}:`, errorBody)

    if (sfResponse.status === 401 || sfResponse.status === 403) {
      throw new Error('Invalid API Key')
    }
    throw new Error(`SiliconFlow API error: ${sfResponse.status}`)
  }

  const data = await sfResponse.json() as SFEmbedResponse
  if (!data.data || data.data.length === 0 || !data.data[0].embedding) {
    throw new Error('Empty embedding returned from API')
  }

  return data.data[0].embedding
}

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
  let vector: number[]
  try {
    vector = await getEmbedding(text, apiKey)
  } catch (err: any) {
    console.error('Embedding error:', err.message)

    if (err.message === 'Invalid API Key') {
      return c.json({ error: 'Invalid API Key' } satisfies ErrorResponse, 502)
    }
    return c.json({ error: err.message || 'Failed to fetch embedding' } satisfies ErrorResponse, 502)
  }

  // ── 4. 存入 data.json ──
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
  }

  // ── 5. 返回向量 ──
  return c.json({
    id,
    embedding: vector,
    model: SF_MODEL,
    usage: {
      total_tokens: 0, // getEmbedding 不返回 usage，置 0
    },
  } satisfies EmbedResponse)
})

/**
 * POST /search
 * 接收文本，向量化后与 data.json 中的向量进行余弦相似度匹配，
 * 返回 similarity >= threshold 的结果，按相似度降序排列
 *
 * Request:  { "text": "搜索文本", "threshold": 0.7 }
 * Response: { "results": [{ "id", "similarity", "payload" }], "total": N }
 */
app.post('/search', async (c) => {
  // ── 1. 解析并校验请求参数 ──
  let body: SearchRequest
  try {
    body = await c.req.json<SearchRequest>()
  } catch {
    return c.json({ error: 'Invalid JSON body' } satisfies ErrorResponse, 400)
  }

  const { text, threshold = 0.7 } = body
  if (!text || typeof text !== 'string' || text.trim().length === 0) {
    return c.json({ error: "Missing or invalid 'text' field" } satisfies ErrorResponse, 400)
  }
  if (typeof threshold !== 'number' || threshold < 0 || threshold > 1) {
    return c.json({ error: 'threshold must be a number between 0 and 1' } satisfies ErrorResponse, 400)
  }

  // ── 2. 检查 API Key ──
  const apiKey = process.env.SILICONFLOW_API_KEY
  if (!apiKey) {
    console.error('SILICONFLOW_API_KEY environment variable is not set')
    return c.json({ error: 'SILICONFLOW_API_KEY not configured' } satisfies ErrorResponse, 500)
  }

  // ── 3. 向量化搜索文本 ──
  let queryVector: number[]
  try {
    queryVector = await getEmbedding(text, apiKey)
  } catch (err: any) {
    console.error('Embedding error:', err.message)
    if (err.message === 'Invalid API Key') {
      return c.json({ error: 'Invalid API Key' } satisfies ErrorResponse, 502)
    }
    return c.json({ error: err.message || 'Failed to fetch embedding' } satisfies ErrorResponse, 502)
  }

  // ── 4. 读取 data.json 并计算相似度 ──
  const records = readDataFile()
  if (records.length === 0) {
    return c.json({ results: [], total: 0 } satisfies SearchResponse)
  }

  const matched: SearchResult[] = []
  for (const record of records) {
    const similarity = cosineSimilarity(queryVector, record.vector)
    if (similarity >= threshold) {
      matched.push({
        id: record.id,
        similarity: Math.round(similarity * 10000) / 10000, // 保留 4 位小数
        payload: record.payload,
      })
    }
  }

  // ── 5. 按相似度降序排列 ──
  matched.sort((a, b) => b.similarity - a.similarity)

  return c.json({
    results: matched,
    total: matched.length,
  } satisfies SearchResponse)
})

// ── 启动服务 ──────────────────────────────────────────

const port = Number(process.env.PORT) || 3000

serve({ fetch: app.fetch, port }, (info) => {
  console.log(`Server running at http://localhost:${info.port}`)
})

export default app
