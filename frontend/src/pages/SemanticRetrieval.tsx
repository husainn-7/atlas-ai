import { useState } from 'react'
import {
  Search,
  BrainCircuit,
  Database,
  Layers,
  Cpu,
  Clock,
  FileText,
  ShieldCheck,
  SlidersHorizontal,
  ChevronDown,
  ChevronUp,
  CheckCircle,
  AlertCircle,
  RefreshCw,
  Zap,
  BookOpen,
  Fingerprint,
  Network,
  Save,
} from 'lucide-react'

import './SemanticRetrieval.css'

const API = '/api/v1'

type Mode = 'search' | 'rag'
type Model = 'light' | 'primary'

type SourceReference = {
  document_id: string
  chunk_id: string
  filename: string
  page_number: number
  chunk_index: number
  start_character: number
  end_character: number
}

type RetrievalResult = {
  rank: number
  source: SourceReference
  text: string
  similarity_score: number
}

type SearchResponse = {
  query: string
  results: RetrievalResult[]
  total_indexed_chunks: number
  retrieved_count: number
  duration_seconds: number
  embedding_model: string
}

type GroundedResponse = {
  query: string
  answer: string
  claims: unknown[]
  citations: unknown[]
  limitations: string[]
  status: string
  retrieved_count: number
  context_characters: number
  generation_performed: boolean
  independently_verified: boolean
  model_name: string | null
  duration_seconds: number
  prompt_tokens: number
  completion_tokens: number
}

async function post<T>(
  path: string,
  payload: Record<string, unknown>,
): Promise<T> {
  const response = await fetch(
    `${API}${path}`,
    {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
    },
  )

  const body = await response.json().catch(() => null)

  if (!response.ok) {
    const detail = body?.detail

    throw new Error(
      typeof detail === 'string'
        ? detail
        : Array.isArray(detail)
          ? detail
              .map(
                (item: { msg?: string }) =>
                  item.msg || 'Invalid request',
              )
              .join('; ')
          : `Request failed (${response.status})`,
    )
  }

  return body as T
}

function formatLabel(value: string) {
  return value
    .replaceAll('_', ' ')
    .replace(/\b\w/g, (letter) => letter.toUpperCase())
}

function formatNumber(value: number | undefined) {
  return typeof value === 'number' &&
    Number.isFinite(value)
    ? value.toLocaleString()
    : '—'
}

function formatDuration(value: number | undefined) {
  if (
    typeof value !== 'number' ||
    !Number.isFinite(value)
  ) {
    return '—'
  }

  return value < 1
    ? `${(value * 1000).toFixed(1)} ms`
    : `${value.toFixed(2)} s`
}

function similarityLabel(score: number) {
  if (score >= 0.75) return 'High similarity'
  if (score >= 0.5) return 'Moderate similarity'
  if (score >= 0.25) return 'Low similarity'

  return 'Very low similarity'
}

function similarityColor(score: number) {
  if (score >= 0.75) return '#34d399'
  if (score >= 0.5) return '#60a5fa'
  if (score >= 0.25) return '#fbbf24'

  return '#94a3b8'
}

function ResultValue({ value }: { value: unknown }) {
  if (value === null || value === undefined) {
    return <span>Not available</span>
  }

  if (typeof value === 'boolean') {
    return <span>{value ? 'Yes' : 'No'}</span>
  }

  if (Array.isArray(value)) {
    if (value.length === 0) {
      return <span>None</span>
    }

    return (
      <div className="sr-value-list">

        {value.map((item, index) => (
          <div
            className="sr-value-item"
            key={index}
          >
            <ResultValue value={item} />
          </div>
        ))}

      </div>
    )
  }

  if (typeof value === 'object') {
    return (
      <div className="sr-nested-value">

        {Object.entries(value).map(
          ([key, item]) => (
            <div key={key}>

              <strong>{formatLabel(key)}</strong>

              <ResultValue value={item} />

            </div>
          ),
        )}

      </div>
    )
  }

  return <span>{String(value)}</span>
}

function RetrievalCard({
  result,
}: {
  result: RetrievalResult
}) {
  const [expanded, setExpanded] = useState(false)

  const score = result.similarity_score

  const color = similarityColor(score)

  const position =
    Math.min(
      100,
      Math.max(0, ((score + 1) / 2) * 100),
    )

  return (
    <article className="sr-result-card">

      <div className="sr-result-heading">

        <div className="sr-rank">
          #{result.rank}
        </div>

        <div className="sr-source-icon">
          <FileText size={23} />
        </div>

        <div className="sr-source-name">

          <strong>
            {result.source.filename}
          </strong>

          <span>
            Page {result.source.page_number}
            {' · '}
            Chunk {result.source.chunk_index + 1}
          </span>

        </div>

        <div
          className="sr-score"
          style={{ color }}
        >

          <strong>{score.toFixed(4)}</strong>

          <span>Cosine similarity</span>

        </div>

      </div>

      <div className="sr-similarity">

        <div className="sr-similarity-label">

          <span>
            Semantic relevance
          </span>

          <strong style={{ color }}>
            {similarityLabel(score)}
          </strong>

        </div>

        <div className="sr-score-track">

          <div className="sr-score-midpoint" />

          <div
            className="sr-score-fill"
            style={{
              width: `${position}%`,
              background: color,
            }}
          />

          <div
            className="sr-score-marker"
            style={{
              left: `${position}%`,
              background: color,
            }}
          />

        </div>

        <div className="sr-score-scale">
          <span>−1</span>
          <span>0</span>
          <span>+1</span>
        </div>

      </div>

      <div className="sr-passage">

        <div className="sr-small-label">
          RETRIEVED PASSAGE
        </div>

        <p>{result.text}</p>

      </div>

      <button
        type="button"
        className="sr-expand-button"
        aria-expanded={expanded}
        onClick={() => setExpanded(!expanded)}
      >

        <Fingerprint size={16} />

        Source metadata

        {expanded
          ? <ChevronUp size={17} />
          : <ChevronDown size={17} />
        }

      </button>

      {expanded && (
        <div className="sr-source-details">

          <div>

            <span>Document identifier</span>

            <code>
              {result.source.document_id}
            </code>

          </div>

          <div>

            <span>Chunk identifier</span>

            <code>
              {result.source.chunk_id}
            </code>

          </div>

          <div>

            <span>Character offsets</span>

            <strong>
              {result.source.start_character}
              {'–'}
              {result.source.end_character}
            </strong>

          </div>

          <div>

            <span>Source page</span>

            <strong>
              {result.source.page_number}
            </strong>

          </div>

        </div>
      )}

    </article>
  )
}

export default function SemanticRetrieval() {
  const [mode, setMode] =
    useState<Mode>('search')

  const [query, setQuery] =
    useState('')

  const [topK, setTopK] =
    useState(5)

  const [minimumScore, setMinimumScore] =
    useState(0.25)

  const [model, setModel] =
    useState<Model>('light')

  const [confirmed, setConfirmed] =
    useState(false)

  const [busy, setBusy] =
    useState(false)

  const [saving, setSaving] =
    useState(false)

  const [saved, setSaved] =
    useState(false)

  const [error, setError] =
    useState('')

  const [saveMessage, setSaveMessage] =
    useState('')

  const [searchResult, setSearchResult] =
    useState<SearchResponse | null>(null)

  const [groundedResult, setGroundedResult] =
    useState<GroundedResponse | null>(null)

  const [elapsed, setElapsed] =
    useState(0)

  const locked = busy || saving

  function changeMode(nextMode: Mode) {
    if (locked) return

    setMode(nextMode)
    setError('')
    setSaveMessage('')
    setConfirmed(false)
    setSaved(false)
    setSearchResult(null)
    setGroundedResult(null)
    setElapsed(0)

    if (nextMode === 'rag') {
      setQuery((current) => current.slice(0, 1000))
    }
  }

  async function executeRetrieval() {
    if (locked) return

    const validatedQuery = query.trim()

    if (!validatedQuery) {
      setError('Enter a research query.')
      return
    }

    if (
      mode === 'rag' &&
      validatedQuery.length > 1000
    ) {
      setError(
        'Grounded queries must not exceed 1000 characters.',
      )
      return
    }

    if (mode === 'rag' && !confirmed) {
      setError(
        'Confirm local AI inference before generating an answer.',
      )
      return
    }

    setBusy(true)
    setError('')
    setSaveMessage('')
    setSaved(false)
    setSearchResult(null)
    setGroundedResult(null)
    setElapsed(0)

    const started = performance.now()

    try {
      if (mode === 'search') {
        const data = await post<SearchResponse>(
          '/retrieval/search',
          {
            query: validatedQuery,
            top_k: topK,
            minimum_score: minimumScore,
          },
        )

        setSearchResult(data)

      } else {
        const data = await post<GroundedResponse>(
          '/retrieval/rag',
          {
            query: validatedQuery,
            model,
            confirmed: true,
          },
        )

        setGroundedResult(data)
      }

    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Retrieval operation failed.',
      )

    } finally {
      setElapsed(
        (performance.now() - started) / 1000,
      )

      setBusy(false)
    }
  }

  async function saveGroundedAnswer() {
    if (!groundedResult || locked || saved) {
      return
    }

    const accepted = window.confirm(
      'Save this grounded answer in the local ATLAS research archive?\n\nResearch records are stored locally without application-level encryption.',
    )

    if (!accepted) return

    setSaving(true)
    setError('')
    setSaveMessage('')

    try {
      const data = await post<{
        status: string
        record_id: string
      }>(
        '/memory/save',
        {
          record_type: 'grounded_answer',
          query: groundedResult.query,
          payload: groundedResult,
          model_name:
            groundedResult.model_name || null,
          tags: [],
          confirmed: true,
        },
      )

      setSaved(true)

      setSaveMessage(
        `Grounded research saved. Record ID: ${data.record_id}`,
      )

    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Unable to save the grounded answer.',
      )

    } finally {
      setSaving(false)
    }
  }

  const searchStats = searchResult
    ? [
        {
          label: 'Retrieved chunks',
          value: formatNumber(
            searchResult.retrieved_count,
          ),
          icon: Layers,
        },
        {
          label: 'Indexed chunks',
          value: formatNumber(
            searchResult.total_indexed_chunks,
          ),
          icon: Database,
        },
        {
          label: 'Retrieval duration',
          value: formatDuration(
            searchResult.duration_seconds,
          ),
          icon: Clock,
        },
        {
          label: 'Highest similarity',
          value:
            searchResult.results.length > 0
              ? Math.max(
                  ...searchResult.results.map(
                    (item) => item.similarity_score,
                  ),
                ).toFixed(4)
              : '—',
          icon: Network,
        },
      ]
    : []

  return (
    <div className="sr-workspace">

      {/* Workspace banner */}

      <section className="sr-banner">

        <div className="sr-banner-content">

          <div className="sr-eyebrow">

            <Search size={15} />

            SEMANTIC KNOWLEDGE INTELLIGENCE

          </div>

          <h2>Search beyond keywords.</h2>

          <p>
            Discover relevant knowledge through
            semantic vector search and generate
            grounded AI answers supported by
            your local research documents.
          </p>

          <div className="sr-banner-tags">

            <span>
              <Database size={14} />
              FAISS vector search
            </span>

            <span>
              <Cpu size={14} />
              MiniLM embeddings
            </span>

            <span>
              <ShieldCheck size={14} />
              Local-first retrieval
            </span>

          </div>

        </div>

        <div className="sr-banner-visual">

          <div className="sr-orbit sr-orbit-one" />

          <div className="sr-orbit sr-orbit-two" />

          <div className="sr-orbit sr-orbit-three" />

          <span className="sr-orbit-dot sr-dot-one" />

          <span className="sr-orbit-dot sr-dot-two" />

          <span className="sr-orbit-dot sr-dot-three" />

          <Search size={43} strokeWidth={1.3} />

        </div>

      </section>

      {/* Retrieval architecture */}

      <section className="sr-architecture">

        {[
          {
            icon: BrainCircuit,
            title: 'Embedding engine',
            value: 'MiniLM-L6-v2',
            description: 'Semantic representation',
          },
          {
            icon: Database,
            title: 'Vector database',
            value: 'FAISS',
            description: 'Local similarity search',
          },
          {
            icon: Network,
            title: 'Vector dimensions',
            value: '384',
            description: 'Embedding architecture',
          },
          {
            icon: BookOpen,
            title: 'Generation mode',
            value: 'RAG',
            description: 'Document-grounded answers',
          },
        ].map((item) => (
          <div
            className="sr-architecture-card"
            key={item.title}
          >

            <div>

              <item.icon size={17} />

              {item.title}

            </div>

            <strong>{item.value}</strong>

            <span>{item.description}</span>

          </div>
        ))}

      </section>

      {/* Research controls */}

      <section className="sr-panel">

        <div className="sr-panel-heading">

          <div>

            <div className="sr-eyebrow">
              RETRIEVAL COMMAND
            </div>

            <h3>Knowledge discovery</h3>

          </div>

          <SlidersHorizontal size={22} />

        </div>

        <div className="sr-mode-grid">

          <button
            type="button"
            disabled={locked}
            aria-pressed={mode === 'search'}
            onClick={() => changeMode('search')}
            className={
              `sr-mode-card ${
                mode === 'search'
                  ? 'sr-mode-active'
                  : ''
              }`
            }
          >

            <div className="sr-mode-icon">
              <Search size={25} />
            </div>

            <div>

              <strong>Semantic Search</strong>

              <p>
                Retrieve relevant document
                passages using vector similarity.
              </p>

              <span>No LLM generation</span>

            </div>

            <div className="sr-mode-radio" />

          </button>

          <button
            type="button"
            disabled={locked}
            aria-pressed={mode === 'rag'}
            onClick={() => changeMode('rag')}
            className={
              `sr-mode-card ${
                mode === 'rag'
                  ? 'sr-mode-active'
                  : ''
              }`
            }
          >

            <div className="sr-mode-icon">
              <BrainCircuit size={25} />
            </div>

            <div>

              <strong>Grounded Answers</strong>

              <p>
                Generate document-supported
                answers with source citations.
              </p>

              <span>Local AI inference</span>

            </div>

            <div className="sr-mode-radio" />

          </button>

        </div>

        <div className="sr-query-container">

          <label htmlFor="sr-query">

            {mode === 'search'
              ? 'Search query'
              : 'Research question'
            }

          </label>

          <textarea
            id="sr-query"
            value={query}
            disabled={locked}
            maxLength={
              mode === 'search' ? 4000 : 1000
            }
            placeholder={
              mode === 'search'
                ? 'Search your knowledge repository using natural language...'
                : 'Ask a question that can be answered using your imported research documents...'
            }
            onChange={(event) =>
              setQuery(event.target.value)
            }
          />

          <div className="sr-query-footer">

            <span>
              Natural language queries supported
            </span>

            <span>
              {query.length}
              {' / '}
              {mode === 'search' ? 4000 : 1000}
            </span>

          </div>

        </div>

        {mode === 'search' && (
          <div className="sr-configuration">

            <div className="sr-config-heading">

              <SlidersHorizontal size={18} />

              <h4>Retrieval configuration</h4>

            </div>

            <div className="sr-slider-grid">

              <div className="sr-slider-card">

                <div className="sr-slider-heading">

                  <label htmlFor="sr-top-k">
                    Maximum results
                  </label>

                  <strong>{topK}</strong>

                </div>

                <input
                  id="sr-top-k"
                  type="range"
                  min={1}
                  max={20}
                  step={1}
                  value={topK}
                  disabled={locked}
                  onChange={(event) =>
                    setTopK(
                      Number(event.target.value),
                    )
                  }
                />

                <div className="sr-slider-scale">
                  <span>1 result</span>
                  <span>20 results</span>
                </div>

                <p>
                  Maximum number of matching
                  document chunks returned.
                </p>

              </div>

              <div className="sr-slider-card">

                <div className="sr-slider-heading">

                  <label htmlFor="sr-min-score">
                    Minimum similarity
                  </label>

                  <strong>
                    {minimumScore.toFixed(2)}
                  </strong>

                </div>

                <input
                  id="sr-min-score"
                  type="range"
                  min={-1}
                  max={1}
                  step={0.05}
                  value={minimumScore}
                  disabled={locked}
                  onChange={(event) =>
                    setMinimumScore(
                      Number(event.target.value),
                    )
                  }
                />

                <div className="sr-slider-scale">
                  <span>−1.00</span>
                  <span>1.00</span>
                </div>

                <p>
                  Exclude passages below the
                  selected cosine similarity threshold.
                </p>

              </div>

            </div>

          </div>
        )}

        {mode === 'rag' && (
          <div className="sr-configuration">

            <div className="sr-config-heading">

              <Cpu size={18} />

              <h4>Generation configuration</h4>

            </div>

            <div className="sr-model-grid">

              {([
                {
                  id: 'light',
                  title: 'Llama 3.2 1B',
                  subtitle: 'Lightweight model',
                  description:
                    'Recommended for lower-powered hardware.',
                },
                {
                  id: 'primary',
                  title: 'Llama 3.2 3B',
                  subtitle: 'Primary model',
                  description:
                    'Higher resource requirements.',
                },
              ] as const).map((item) => (
                <button
                  type="button"
                  key={item.id}
                  disabled={locked}
                  aria-pressed={model === item.id}
                  className={
                    `sr-model-card ${
                      model === item.id
                        ? 'sr-model-active'
                        : ''
                    }`
                  }
                  onClick={() => setModel(item.id)}
                >

                  <Cpu size={22} />

                  <strong>{item.title}</strong>

                  <span>{item.subtitle}</span>

                  <p>{item.description}</p>

                </button>
              ))}

            </div>

            <label className="sr-confirmation">

              <input
                type="checkbox"
                checked={confirmed}
                disabled={locked}
                onChange={(event) =>
                  setConfirmed(
                    event.target.checked,
                  )
                }
              />

              <span>
                I confirm local AI inference using
                relevant passages from my imported
                documents. Generation may take
                additional time on CPU hardware.
              </span>

            </label>

            <p className="sr-config-note">

              Grounded-answer retrieval settings
              are controlled by the backend.
              Search-mode sliders do not apply
              to this operation.

            </p>

          </div>
        )}

        <button
          type="button"
          className="sr-launch-button"
          disabled={
            locked ||
            !query.trim() ||
            (mode === 'rag' && !confirmed)
          }
          onClick={executeRetrieval}
        >

          {busy
            ? <RefreshCw
                size={19}
                className="sr-spin"
              />
            : mode === 'search'
              ? <Search size={19} />
              : <Zap size={19} />
          }

          {busy
            ? mode === 'search'
              ? 'Searching knowledge base...'
              : 'Generating grounded answer...'
            : mode === 'search'
              ? 'Execute semantic search'
              : 'Generate grounded answer'
          }

        </button>

      </section>

      {/* Error feedback */}

      {error && (
        <div className="sr-error" role="alert">

          <AlertCircle size={22} />

          <div>

            <strong>Operation unsuccessful</strong>

            <p>{error}</p>

            <span>
              If the semantic index is missing
              or outdated, rebuild it from the
              Document Library.
            </span>

          </div>

        </div>
      )}

      {/* Pending request */}

      {busy && (
        <section
          className="sr-panel sr-processing"
          role="status"
        >

          <div className="sr-processing-icon">

            {mode === 'search'
              ? <Search size={34} />
              : <BrainCircuit size={34} />
            }

          </div>

          <h3>

            {mode === 'search'
              ? 'Retrieving relevant knowledge'
              : 'Generating document-grounded intelligence'
            }

          </h3>

          <p>

            {mode === 'search'
              ? 'The embedding engine is searching the local FAISS index.'
              : 'The backend is retrieving relevant passages and processing the grounded research request.'
            }

          </p>

          <span>

            <Clock size={16} />

            Awaiting backend response

          </span>

        </section>
      )}

      {/* Semantic search results */}

      {searchResult && (
        <section className="sr-panel">

          <div className="sr-panel-heading">

            <div>

              <div className="sr-eyebrow">
                RETRIEVAL INTELLIGENCE
              </div>

              <h3>Semantic search results</h3>

            </div>

            <span className="sr-result-status">

              <CheckCircle size={17} />

              Search completed

            </span>

          </div>

          <div className="sr-executed-query">

            <span>EXECUTED QUERY</span>

            <strong>
              {searchResult.query}
            </strong>

          </div>

          <div className="sr-metrics-grid">

            {searchStats.map((item) => (
              <div
                className="sr-metric-card"
                key={item.label}
              >

                <div>

                  <item.icon size={16} />

                  {item.label}

                </div>

                <strong>{item.value}</strong>

              </div>
            ))}

          </div>

          <div className="sr-search-meta">

            <span>

              <Cpu size={15} />

              {searchResult.embedding_model}

            </span>

            <span>

              <Clock size={15} />

              Request: {formatDuration(elapsed)}

            </span>

          </div>

          <div className="sr-results-header">

            <h4>Ranked document passages</h4>

            <span>

              {searchResult.retrieved_count}
              {' matching chunks'}

            </span>

          </div>

          {searchResult.results.length === 0 ? (
            <div className="sr-empty">

              <Search size={44} strokeWidth={1.2} />

              <h4>No matching passages</h4>

              <p>
                No indexed document chunks met
                your selected similarity threshold.
                Try a different query, adjust the
                threshold or import more documents.
              </p>

            </div>
          ) : (
            <div className="sr-results-list">

              {searchResult.results.map((item) => (
                <RetrievalCard
                  key={item.source.chunk_id}
                  result={item}
                />
              ))}

            </div>
          )}

          <div className="sr-result-note">

            <AlertCircle size={17} />

            <span>
              Cosine similarity measures semantic
              proximity between embeddings.
              It is not a factual accuracy,
              confidence or verification score.
              Similarity descriptions are
              interface-level heuristics.
            </span>

          </div>

        </section>
      )}

      {/* Grounded answer */}

      {groundedResult && (
        <section className="sr-panel sr-grounded-result">

          <div className="sr-panel-heading">

            <div>

              <div className="sr-eyebrow">
                GROUNDED RESEARCH OUTPUT
              </div>

              <h3>Document-grounded answer</h3>

            </div>

            <button
              type="button"
              className="sr-secondary-button"
              disabled={saving || saved}
              onClick={saveGroundedAnswer}
            >

              {saving
                ? <RefreshCw
                    size={17}
                    className="sr-spin"
                  />
                : saved
                  ? <CheckCircle size={17} />
                  : <Save size={17} />
              }

              {saving
                ? 'Saving...'
                : saved
                  ? 'Research saved'
                  : 'Save research'
              }

            </button>

          </div>

          <div
            className={
              `sr-evidence-status ${
                groundedResult.status ===
                'insufficient_evidence'
                  ? 'sr-evidence-warning'
                  : ''
              }`
            }
          >

            {groundedResult.status ===
            'insufficient_evidence'
              ? <AlertCircle size={21} />
              : <ShieldCheck size={21} />
            }

            <div>

              <strong>

                {formatLabel(
                  groundedResult.status,
                )}

              </strong>

              <span>
                Document grounding does not
                constitute independent factual
                verification.
              </span>

            </div>

          </div>

          <div className="sr-executed-query">

            <span>RESEARCH QUESTION</span>

            <strong>
              {groundedResult.query}
            </strong>

          </div>

          <div className="sr-answer-content">

            <div className="sr-small-label">
              GENERATED ANSWER
            </div>

            <p>{groundedResult.answer}</p>

          </div>

          <div className="sr-grounded-metrics">

            {[
              {
                label: 'Retrieved chunks',
                value: formatNumber(
                  groundedResult.retrieved_count,
                ),
              },
              {
                label: 'Context characters',
                value: formatNumber(
                  groundedResult.context_characters,
                ),
              },
              {
                label: 'Execution duration',
                value: formatDuration(
                  groundedResult.duration_seconds,
                ),
              },
              {
                label: 'Generation performed',
                value:
                  groundedResult.generation_performed
                    ? 'Yes'
                    : 'No',
              },
              {
                label: 'Model',
                value:
                  groundedResult.model_name ||
                  'Not used',
              },
              {
                label: 'Completion tokens',
                value: formatNumber(
                  groundedResult.completion_tokens,
                ),
              },
            ].map((item) => (
              <div
                className="sr-metric-card"
                key={item.label}
              >

                <div>{item.label}</div>

                <strong>{item.value}</strong>

              </div>
            ))}

          </div>

          <div className="sr-report-section">

            <h4>

              <BookOpen size={18} />

              Supporting claims

            </h4>

            <ResultValue
              value={groundedResult.claims}
            />

          </div>

          <div className="sr-report-section">

            <h4>

              <FileText size={18} />

              Source citations

            </h4>

            <ResultValue
              value={groundedResult.citations}
            />

          </div>

          <div className="sr-report-section">

            <h4>

              <AlertCircle size={18} />

              Research limitations

            </h4>

            <ResultValue
              value={groundedResult.limitations}
            />

          </div>

          <details className="sr-raw-details">

            <summary>
              Complete backend response
            </summary>

            <ResultValue
              value={groundedResult}
            />

          </details>

          {saveMessage && (
            <div
              className="sr-success"
              role="status"
            >

              <CheckCircle size={20} />

              <span>{saveMessage}</span>

            </div>
          )}

        </section>
      )}

      {/* Research policy */}

      <section className="sr-policy">

        <ShieldCheck size={26} />

        <div>

          <h4>Responsible knowledge retrieval</h4>

          <p>
            ATLAS searches your locally indexed
            documents. Grounded answers depend on
            the quality and relevance of those
            documents. Retrieved passages and
            generated claims should be reviewed
            before being relied upon.
          </p>

        </div>

      </section>

    </div>
  )
}