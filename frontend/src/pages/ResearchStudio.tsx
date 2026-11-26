
import { useState } from 'react'
import {
  BrainCircuit,
  Sparkles,
  Network,
  Play,
  Clock,
  Database,
  ShieldCheck,
  AlertCircle,
  Cpu,
  Zap,
  CheckCircle,
  FileText,
} from 'lucide-react'

import './ResearchStudio.css'

type ResearchMode = 'structured' | 'workflow'
type ModelChoice = 'light' | 'primary'
type ResearchDepth = 'quick' | 'standard' | 'deep'

type ResearchResponse = {
  query: string
  model: string
  result: Record<string, unknown>
  metrics: Record<string, unknown>
  independently_verified: boolean
}

async function post<T>(
  path: string,
  payload: unknown,
): Promise<T> {
  const response = await fetch(`/api/v1${path}`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(payload),
  })

  const data = await response.json()

  if (!response.ok) {
    throw new Error(
      typeof data.detail === 'string'
        ? data.detail
        : `Request failed (${response.status})`,
    )
  }

  return data as T
}

function RenderValue({ value }: { value: unknown }) {
  if (value === null || value === undefined) {
    return <span>Not available</span>
  }

  if (typeof value === 'boolean') {
    return <span>{value ? 'Yes' : 'No'}</span>
  }

  if (Array.isArray(value)) {
    return (
      <ul className="result-list">
        {value.map((item, index) => (
          <li key={index}>
            <RenderValue value={item} />
          </li>
        ))}
      </ul>
    )
  }

  if (typeof value === 'object') {
    return (
      <div className="nested-result">
        {Object.entries(value).map(([key, item]) => (
          <div key={key}>
            <strong>{key.replaceAll('_', ' ')}</strong>
            <RenderValue value={item} />
          </div>
        ))}
      </div>
    )
  }

  return <p>{String(value)}</p>
}

export default function ResearchStudio() {
  const [objective, setObjective] = useState('')
  const [mode, setMode] =
    useState<ResearchMode>('structured')

  const [model, setModel] =
    useState<ModelChoice>('light')

  const [depth, setDepth] =
    useState<ResearchDepth>('quick')

  const [revisions, setRevisions] = useState(0)
  const [confirmed, setConfirmed] = useState(false)

  const [busy, setBusy] = useState(false)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [saveMessage, setSaveMessage] = useState('')

  const [result, setResult] =
    useState<ResearchResponse | null>(null)

  const [resultMode, setResultMode] =
    useState<ResearchMode>('structured')

  const [duration, setDuration] = useState(0)

  async function runResearch() {
    if (objective.trim().length < 5) {
      setError('Enter a valid research objective.')
      return
    }

    if (mode === 'workflow' && !confirmed) {
      setError('Confirm multi-agent workflow execution.')
      return
    }

    setError('')
    setSaveMessage('')
    setResult(null)
    setBusy(true)

    const started = performance.now()

    try {
      const payload =
        mode === 'structured'
          ? {
              objective: objective.trim(),
              model,
            }
          : {
              objective: objective.trim(),
              model,
              depth,
              max_revisions: revisions,
              confirmed: true,
            }

      const response = await post<ResearchResponse>(
        `/research/${mode}`,
        payload,
      )

      setResult(response)
      setResultMode(mode)

    } catch (exception) {
      setError(
        exception instanceof Error
          ? exception.message
          : 'Research execution failed.',
      )
    } finally {
      setDuration(
        (performance.now() - started) / 1000,
      )

      setBusy(false)
    }
  }

  async function saveResearch() {
    if (!result || saving) return

    const permission = window.confirm(
      'Save this research result to the unencrypted local SQLite database?',
    )

    if (!permission) return

    setSaving(true)
    setSaveMessage('')
    setError('')

    try {
      const response = await post<{
        record_id: string
      }>('/memory/save', {
        record_type:
          resultMode === 'structured'
            ? 'structured_answer'
            : 'research_report',

        query: result.query,
        payload: result.result,
        model_name: result.model,
        tags: [],
        confirmed: true,
      })

      setSaveMessage(
        `Research saved. Record ID: ${response.record_id}`,
      )
    } catch (exception) {
      setError(
        exception instanceof Error
          ? exception.message
          : 'Unable to save research.',
      )
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="research-studio">

      <div className="studio-banner">
        <div className="studio-banner-icon">
          <BrainCircuit size={34} strokeWidth={1.3} />
        </div>

        <div>
          <span className="studio-overline">
            INTELLIGENCE GENERATION
          </span>
          <h2>Research without boundaries.</h2>
          <p>
            Transform complex questions into structured
            research using local artificial intelligence.
          </p>
        </div>
      </div>

      <div className="studio-layout">

        <section className="studio-panel">

          <div className="studio-panel-heading">
            <Sparkles size={19} />
            <h3>Research objective</h3>
          </div>

          <textarea
            className="objective-input"
            placeholder="What would you like to investigate?"
            value={objective}
            onChange={(event) =>
              setObjective(event.target.value)
            }
            maxLength={4000}
            disabled={busy}
          />

          <div className="character-counter">
            {objective.length} / 4000 characters
          </div>

          <h4>Research mode</h4>

          <div className="mode-options">

            <button
              disabled={busy}
              className={
                mode === 'structured'
                  ? 'mode-option selected'
                  : 'mode-option'
              }
              onClick={() => {
                setMode('structured')
                setConfirmed(false)
              }}
            >
              <Zap size={22} />
              <strong>Structured research</strong>
              <small>
                Single-model analysis and key findings.
              </small>
            </button>

            <button
              disabled={busy}
              className={
                mode === 'workflow'
                  ? 'mode-option selected'
                  : 'mode-option'
              }
              onClick={() => setMode('workflow')}
            >
              <Network size={22} />
              <strong>Multi-agent research</strong>
              <small>
                Six specialised agents with orchestration.
              </small>
            </button>

          </div>

          {mode === 'workflow' && (
            <div className="workflow-settings">

              <label>
                Research depth
                <select
                  value={depth}
                  disabled={busy}
                  onChange={(event) =>
                    setDepth(
                      event.target.value as ResearchDepth,
                    )
                  }
                >
                  <option value="quick">
                    Quick — 2 tasks
                  </option>
                  <option value="standard">
                    Standard — 3–4 tasks
                  </option>
                  <option value="deep">
                    Deep — 5 tasks
                  </option>
                </select>
              </label>

              <label>
                Revision limit
                <select
                  value={revisions}
                  disabled={busy}
                  onChange={(event) =>
                    setRevisions(
                      Number(event.target.value),
                    )
                  }
                >
                  <option value={0}>Disabled</option>
                  <option value={1}>One revision</option>
                  <option value={2}>Two revisions</option>
                </select>
              </label>

              <label className="confirmation-row">
                <input
                  type="checkbox"
                  checked={confirmed}
                  disabled={busy}
                  onChange={(event) =>
                    setConfirmed(event.target.checked)
                  }
                />
                I confirm multi-agent execution, which
                may require several minutes of local inference.
              </label>

            </div>
          )}

          <button
            className="primary-button launch-button"
            disabled={busy || objective.trim().length < 5}
            onClick={() => void runResearch()}
          >
            {busy
              ? <Cpu size={18} className="spinning" />
              : <Play size={18} />}

            {busy
              ? 'Research in progress...'
              : 'Initiate research'}
          </button>

        </section>

        <aside className="studio-settings">

          <section className="studio-panel">
            <div className="studio-panel-heading">
              <Cpu size={19} />
              <h3>Model configuration</h3>
            </div>

            <button
              disabled={busy}
              className={
                model === 'light'
                  ? 'model-option selected'
                  : 'model-option'
              }
              onClick={() => setModel('light')}
            >
              <Zap size={19} />
              <div>
                <strong>Llama 3.2 1B</strong>
                <small>Lightweight · CPU optimised</small>
              </div>
            </button>

            <button
              disabled={busy}
              className={
                model === 'primary'
                  ? 'model-option selected'
                  : 'model-option'
              }
              onClick={() => setModel('primary')}
            >
              <BrainCircuit size={19} />
              <div>
                <strong>Llama 3.2 3B</strong>
                <small>Primary · Higher resource usage</small>
              </div>
            </button>

            <div className="studio-note">
              All language model inference runs locally
              through Ollama.
            </div>
          </section>

          <section className="studio-panel">
            <div className="studio-panel-heading">
              <ShieldCheck size={19} />
              <h3>Research policy</h3>
            </div>

            <div className="policy-line">
              <span>Automatic external search</span>
              <strong>Disabled</strong>
            </div>

            <div className="policy-line">
              <span>Automatic saving</span>
              <strong>Disabled</strong>
            </div>

            <div className="studio-note">
              Generated findings are independently
              unverified. Evidence retrieval is available
              through separate research modules.
            </div>
          </section>

        </aside>

      </div>

      {error && (
        <div className="studio-error" role="alert">
          <AlertCircle size={19} />
          {error}
        </div>
      )}

      {busy && (
        <section className="research-processing">
          <div className="processing-ring" />
          <h3>ATLAS is processing your objective</h3>
          <p>
            The local language model is executing.
            Keep the backend running.
          </p>
          <small>
            Execution progress is not yet streamed
            from the backend.
          </small>
        </section>
      )}

      {result && (
        <section className="studio-panel research-result">

          <div className="result-header">
            <div>
              <span className="studio-overline">
                RESEARCH OUTPUT
              </span>
              <h2>
                {String(
                  result.result.title
                  ?? result.result.topic
                  ?? 'Research report',
                )}
              </h2>
            </div>

            <button
              className="secondary-button"
              disabled={saving}
              onClick={() => void saveResearch()}
            >
              <Database size={16} />
              {saving ? 'Saving...' : 'Save research'}
            </button>
          </div>

          <div className="result-metadata">
            <span>
              <Clock size={14} />
              {duration.toFixed(2)} seconds
            </span>
            <span>
              <Cpu size={14} />
              {result.model}
            </span>
            <span>
              <FileText size={14} />
              Independently unverified
            </span>
          </div>

          {Object.entries(result.result).map(
            ([key, value]) => (
              <article
                className="result-section"
                key={key}
              >
                <h3>{key.replaceAll('_', ' ')}</h3>
                <RenderValue value={value} />
              </article>
            ),
          )}

          <article className="result-section">
            <h3>Execution metrics</h3>
            <RenderValue value={result.metrics} />
          </article>

          {saveMessage && (
            <div className="studio-success">
              <CheckCircle size={18} />
              {saveMessage}
            </div>
          )}

        </section>
      )}

    </div>
  )
}
