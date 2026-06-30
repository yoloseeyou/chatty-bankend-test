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

/** 语义分块请求体 */
interface ChunkRequest {
  text: string
}

/** 单条分块结果 */
interface ChunkResult {
  id: string
  content: string
  charCount: number
}

/** 语义分块响应 */
interface ChunkResponse {
  chunks: ChunkResult[]
  total: number
  originalCharCount: number
}

// ── 常量 ──────────────────────────────────────────────

const SF_API_BASE = 'https://api.siliconflow.cn/v1/embeddings'
const SF_MODEL = 'BAAI/bge-m3'
const DATA_FILE = join(import.meta.dirname, '..', 'data.json')

/** 语义分块：每个分块的最大字符数 */
const CHUNK_MAX_CHARS = 300

/** 相似度断崖最低兜底阈值 */
const CLIFF_FLOOR_SIMILARITY = 0.3

/** 断崖检测标准差倍数 */
const CLIFF_STDDEV_MULTIPLIER = 1.0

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

// ── 语义分块工具函数 ──────────────────────────────────

/** 将文本按中英文句子标点拆分为句子数组 */
function splitSentences(text: string): string[] {
  // 按 。！？.!? 以及换行符拆分，保留分隔符后的内容
  const raw = text.split(/(?<=[。！？.!?\n])\s*/)
  return raw
    .map(s => s.trim())
    .filter(s => s.length > 0)
}

/** 批量调用 SiliconFlow Embedding API，返回每个句子的向量 */
async function getBatchEmbeddings(sentences: string[], apiKey: string): Promise<number[][]> {
  const sfResponse = await fetch(SF_API_BASE, {
    method: 'POST',
    headers: {
      'Authorization': `Bearer ${apiKey}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      model: SF_MODEL,
      input: sentences.map(s => s.trim()).filter(s => s.length > 0),
    }),
  })

  if (!sfResponse.ok) {
    const errorBody = await sfResponse.text().catch(() => 'Unknown error')
    console.error(`SiliconFlow batch API error ${sfResponse.status}:`, errorBody)

    if (sfResponse.status === 401 || sfResponse.status === 403) {
      throw new Error('Invalid API Key')
    }
    throw new Error(`SiliconFlow batch API error: ${sfResponse.status}`)
  }

  const data = await sfResponse.json() as SFEmbedResponse
  if (!data.data || data.data.length === 0) {
    throw new Error('Empty batch embeddings returned from API')
  }

  // 按 index 排序确保顺序一致
  return data.data
    .sort((a, b) => a.index - b.index)
    .map(item => item.embedding)
}

/** 对多个向量逐维取平均（均值池化） */
function averageVectors(vectors: number[][]): number[] {
  if (vectors.length === 0) return []
  const dim = vectors[0].length
  const result = new Array(dim).fill(0)
  for (const vec of vectors) {
    for (let i = 0; i < dim; i++) {
      result[i] += vec[i]
    }
  }
  for (let i = 0; i < dim; i++) {
    result[i] /= vectors.length
  }
  return result
}

/** 计算标准差 */
function standardDeviation(values: number[], mean: number): number {
  if (values.length <= 1) return 0
  const squaredDiffs = values.map(v => (v - mean) ** 2)
  return Math.sqrt(squaredDiffs.reduce((a, b) => a + b, 0) / (values.length - 1))
}

/**
 * 检测语义断崖索引
 * 返回应该切分的句子索引列表（在该索引之后切分）
 * 策略：相邻句子余弦相似度低于 max(CLIFF_FLOOR, mean - CLIFF_STDDEV_MULTIPLIER × std) 处标记为断崖
 */
function detectCliffIndices(vectors: number[][]): number[] {
  if (vectors.length < 2) return []

  // 计算相邻句子对的余弦相似度
  const similarities: number[] = []
  for (let i = 0; i < vectors.length - 1; i++) {
    similarities.push(cosineSimilarity(vectors[i], vectors[i + 1]))
  }

  // 计算均值和标准差
  const mean = similarities.reduce((a, b) => a + b, 0) / similarities.length
  const std = standardDeviation(similarities, mean)

  // 断崖阈值：均值减去 N 倍标准差，但不低于兜底值
  const threshold = Math.max(CLIFF_FLOOR_SIMILARITY, mean - CLIFF_STDDEV_MULTIPLIER * std)

  console.log(`[semanticChunk] similarities: mean=${mean.toFixed(4)}, std=${std.toFixed(4)}, threshold=${threshold.toFixed(4)}`)

  // 标记低于阈值的相邻对——在该对之后切分（即第二个句子的索引处）
  const cliffIndices: number[] = []
  for (let i = 0; i < similarities.length; i++) {
    if (similarities[i] < threshold) {
      cliffIndices.push(i + 1) // 在 sentences[i] 之后、sentences[i+1] 之前切分
      console.log(`[semanticChunk] cliff at sentence ${i + 1}, similarity=${similarities[i].toFixed(4)}`)
    }
  }

  return cliffIndices
}

/**
 * 根据断崖索引组装分块，并强制保证每个分块 ≤ CHUNK_MAX_CHARS
 * @param sentences 句子数组
 * @param cliffIndices 断崖索引（在这些索引处切分）
 * @returns 分块文本数组
 */
function buildChunks(sentences: string[], cliffIndices: number[]): string[] {
  const chunks: string[] = []
  const cliffSet = new Set(cliffIndices)

  let currentChunk = ''

  for (let i = 0; i < sentences.length; i++) {
    const sentence = sentences[i]

    // 如果单个句子超过 CHUNK_MAX_CHARS，强制按字符数硬切
    if (sentence.length > CHUNK_MAX_CHARS) {
      // 先保存当前积累的分块
      if (currentChunk.length > 0) {
        chunks.push(currentChunk.trim())
        currentChunk = ''
      }
      // 硬切超长句子
      for (let pos = 0; pos < sentence.length; pos += CHUNK_MAX_CHARS) {
        chunks.push(sentence.slice(pos, pos + CHUNK_MAX_CHARS).trim())
      }
      continue
    }

    const candidate = currentChunk ? currentChunk + sentence : sentence

    // 是否需要在此处切分：断崖点 或者 拼接后会超限
    const isCliff = cliffSet.has(i) && currentChunk.length > 0
    const wouldExceed = candidate.length > CHUNK_MAX_CHARS

    if (isCliff || wouldExceed) {
      // 保存当前分块，开始新分块
      if (currentChunk.length > 0) {
        chunks.push(currentChunk.trim())
      }
      currentChunk = sentence
    } else {
      currentChunk = candidate
    }
  }

  // 保存最后一个分块
  if (currentChunk.trim().length > 0) {
    chunks.push(currentChunk.trim())
  }

  return chunks
}

/**
 * 语义分块核心编排函数
 * 1. 拆句 → 2. 批量向量化 → 3. 检测断崖 → 4. 组装分块 → 5. 均值池化 → 6. 构建 VectorRecord[]
 */
async function semanticChunk(text: string, apiKey: string): Promise<VectorRecord[]> {
  const trimmed = text.trim()

  // ── 1. 拆句 ──
  const sentences = splitSentences(trimmed)
  console.log(`[semanticChunk] split into ${sentences.length} sentences`)

  if (sentences.length === 0) {
    return []
  }

  // ── 2. 批量向量化 ──
  const vectors = await getBatchEmbeddings(sentences, apiKey)
  console.log(`[semanticChunk] got ${vectors.length} vectors`)

  if (vectors.length !== sentences.length) {
    throw new Error(`Mismatch: ${sentences.length} sentences but ${vectors.length} vectors returned`)
  }

  // ── 3. 检测断崖 ──
  const cliffIndices = detectCliffIndices(vectors)

  // ── 4. 组装分块 ──
  const chunkTexts = buildChunks(sentences, cliffIndices)
  console.log(`[semanticChunk] built ${chunkTexts.length} chunks`)

  // ── 5 & 6. 为每个分块构建 VectorRecord ──
  const records: VectorRecord[] = []
  let sentenceCursor = 0

  for (const chunkText of chunkTexts) {
    // 计算该分块包含哪些句子（通过文本拼接长度推算）
    const chunkVectors: number[][] = []
    let accumulated = ''
    const target = chunkText

    while (sentenceCursor < sentences.length) {
      const next = accumulated ? accumulated + sentences[sentenceCursor] : sentences[sentenceCursor]
      // 检查当前句子是否属于此分块
      if (target.startsWith(next) || target.includes(sentences[sentenceCursor].trim())) {
        chunkVectors.push(vectors[sentenceCursor])
        accumulated = next
        sentenceCursor++
        if (accumulated.trim() === target.trim()) break
      } else {
        break
      }
    }

    const pooledVector = chunkVectors.length > 0
      ? averageVectors(chunkVectors)
      : vectors[0].map(() => 0) // fallback：不应出现

    records.push({
      id: randomUUID(),
      vector: pooledVector,
      payload: { content: chunkText },
    })
  }

  return records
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

/**
 * POST /chunk
 * 接收长文本（>300字），通过语义分块算法拆分为多个段落，
 * 每个段落向量化后存入 data.json
 *
 * 算法流程：
 *   1. 正则拆句 → 2. 批量向量化 → 3. 相邻句子余弦相似度计算
 *   → 4. 断崖检测 → 5. 组装分块（≤300字） → 6. 均值池化 → 7. 存入 data.json
 *
 * Request:  { "text": "一篇超过300字的长文章..." }
 * Response: { "chunks": [{ "id", "content", "charCount" }], "total": N, "originalCharCount": N }
 */
app.post('/chunk', async (c) => {
  // ── 1. 解析并校验请求参数 ──
  let body: ChunkRequest
  try {
    body = await c.req.json<ChunkRequest>()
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

  const trimmedText = text.trim()
  const originalCharCount = trimmedText.length

  // ── 3. 短文本走快速路径：单条嵌入 ──
  if (originalCharCount <= CHUNK_MAX_CHARS) {
    try {
      const vector = await getEmbedding(trimmedText, apiKey)
      const id = randomUUID()
      const record: VectorRecord = {
        id,
        vector,
        payload: { content: trimmedText },
      }
      appendToDataFile(record)
      console.log(`[chunk] short text embedded as single chunk, id: ${id}`)
      return c.json({
        chunks: [{ id, content: trimmedText, charCount: originalCharCount }],
        total: 1,
        originalCharCount,
      } satisfies ChunkResponse)
    } catch (err: any) {
      console.error('[chunk] short text embedding error:', err.message)
      if (err.message === 'Invalid API Key') {
        return c.json({ error: 'Invalid API Key' } satisfies ErrorResponse, 502)
      }
      return c.json({ error: err.message || 'Failed to process text' } satisfies ErrorResponse, 502)
    }
  }

  // ── 4. 长文本语义分块 ──
  let records: VectorRecord[]
  try {
    records = await semanticChunk(trimmedText, apiKey)
  } catch (err: any) {
    console.error('[chunk] semantic chunking error:', err.message)
    if (err.message === 'Invalid API Key') {
      return c.json({ error: 'Invalid API Key' } satisfies ErrorResponse, 502)
    }
    return c.json({ error: err.message || 'Failed to chunk text' } satisfies ErrorResponse, 502)
  }

  if (records.length === 0) {
    return c.json({ error: 'No chunks produced' } satisfies ErrorResponse, 500)
  }

  // ── 5. 批量存入 data.json ──
  try {
    const allData = readDataFile()
    for (const record of records) {
      allData.push(record)
      console.log(`[chunk] saved chunk id: ${record.id}, length: ${record.payload.content.length}`)
    }
    writeFileSync(DATA_FILE, JSON.stringify(allData, null, 2), 'utf-8')
  } catch (err) {
    console.error('[chunk] failed to write data.json:', err)
    return c.json({ error: 'Failed to persist chunks' } satisfies ErrorResponse, 500)
  }

  // ── 6. 返回分块结果 ──
  const chunkResults: ChunkResult[] = records.map(r => ({
    id: r.id,
    content: r.payload.content,
    charCount: r.payload.content.length,
  }))

  return c.json({
    chunks: chunkResults,
    total: chunkResults.length,
    originalCharCount,
  } satisfies ChunkResponse)
})

// ── 启动服务 ──────────────────────────────────────────

const port = Number(process.env.PORT) || 3000

serve({ fetch: app.fetch, port }, (info) => {
  console.log(`Server running at http://localhost:${info.port}`)
})

export default app
