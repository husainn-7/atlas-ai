import { useState } from 'react'
import {
  BrainCircuit,
  Network,
  Search,
  Layers,
  ShieldCheck,
  FileText,
  Activity,
  Clock,
  Cpu,
  Play,
  CheckCircle,
  AlertCircle,
  ArrowRight,
  RefreshCw,
  Zap,
} from 'lucide-react'

import './AgentOrchestration.css'

const agents = [
  {
    id: 'planner',
    number: '01',
    name: 'Planner',
    role: 'Strategic decomposition',
    description:
      'Transforms a research objective into a structured plan and identifies the tasks required to investigate it.',
    responsibilities: [
      'Interpret research objectives',
      'Define research tasks',
      'Establish investigation priorities',
    ],
    icon: BrainCircuit,
    color: '#818cf8',
  },
  {
    id: 'researcher',
    number: '02',
    name: 'Researcher',
    role: 'Knowledge exploration',
    description:
      'Investigates assigned research tasks and produces preliminary findings using the selected language model.',
    responsibilities: [
      'Investigate research questions',
      'Generate preliminary findings',
      'Identify relevant concepts',
    ],
    icon: Search,
    color: '#38bdf8',
  },
  {
    id: 'analyst',
    number: '03',
    name: 'Analyst',
    role: 'Intelligence analysis',
    description:
      'Examines research findings, identifies relationships and develops structured analytical conclusions.',
    responsibilities: [
      'Analyse research findings',
      'Identify patterns and relationships',
      'Develop analytical conclusions',
    ],
    icon: Layers,
    color: '#2dd4bf',
  },
  {
    id: 'critic',
    number: '04',
    name: 'Critic',
    role: 'Critical evaluation',
    description:
      'Evaluates the quality of the analysis and identifies weaknesses, unsupported assumptions and potential gaps.',
    responsibilities: [
      'Challenge analytical conclusions',
      'Identify logical weaknesses',
      'Recommend necessary revisions',
    ],
    icon: Activity,
    color: '#fbbf24',
  },
  {
    id: 'verifier',
    number: '05',
    name: 'Verifier',
    role: 'Internal consistency',
    description:
      'Examines findings for internal consistency and highlights claims requiring further verification.',
    responsibilities: [
      'Review claim consistency',
      'Identify unsupported conclusions',
      'Flag verification requirements',
    ],
    icon: ShieldCheck,
    color: '#34d399',
  },
  {
    id: 'synthesizer',
    number: '06',
    name: 'Synthesizer',
    role: 'Report generation',
    description:
      'Combines the outputs of the research agents into a unified and structured research report.',
    responsibilities: [
      'Consolidate agent findings',
      'Organise research conclusions',
      'Generate the final report',
    ],
    icon: FileText,
    color: '#c084fc',
  },
]

type Model = 'light' | 'primary'
type Depth = 'quick' | 'standard' | 'deep'

type WorkflowResponse = {
  query: string
  model: string
  result: Record<string, unknown>
  metrics: Record<string, unknown>
  independently_verified: boolean
}

function formatLabel(value: string) {
  return value
    .replaceAll('_', ' ')
    .replace(/\b\w/g, (letter) => letter.toUpperCase())
}

function WorkflowValue({ value }: { value: unknown }) {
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
      <ul className="ao-value-list">
        {value.map((item, index) => (
          <li key={index}>
            <WorkflowValue value={item} />
          </li>
        ))}
      </ul>
    )
  }

  if (typeof value === 'object') {
    return (
      <div className="ao-nested-value">
        {Object.entries(value).map(([key, item]) => (
          <div key={key}>
            <strong>{formatLabel(key)}</strong>
            <WorkflowValue value={item} />
          </div>
        ))}
      </div>
    )
  }

  return <span>{String(value)}</span>
}

export default function AgentOrchestration() {
  const [selectedAgent, setSelectedAgent] =
    useState('planner')

  const [objective, setObjective] = useState('')
  const [model, setModel] = useState<Model>('light')
  const [depth, setDepth] = useState<Depth>('quick')
  const [revisions, setRevisions] = useState(0)
  const [confirmed, setConfirmed] = useState(false)

  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] =
    useState<WorkflowResponse | null>(null)

  const [duration, setDuration] = useState(0)

  const activeAgent =
    agents.find((agent) => agent.id === selectedAgent)
    ?? agents[0]

  const ActiveIcon = activeAgent.icon

  async function executeWorkflow() {
    if (busy) return

    if (objective.trim().length < 5) {
      setError('Enter a valid research objective.')
      return
    }

    if (!confirmed) {
      setError('Confirm local workflow execution first.')
      return
    }

    setBusy(true)
    setError('')
    setResult(null)
    setDuration(0)

    const started = performance.now()

    try {
      const response = await fetch(
        '/api/v1/research/workflow',
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            objective: objective.trim(),
            model,
            depth,
            max_revisions: revisions,
            confirmed: true,
          }),
        },
      )

      if (!response.ok) {
        const body = await response.json().catch(() => null)

        throw new Error(
          typeof body?.detail === 'string'
            ? body.detail
            : `Workflow request failed (${response.status})`,
        )
      }

      const data: WorkflowResponse = await response.json()

      setResult(data)

    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'An unexpected workflow error occurred.',
      )
    } finally {
      setDuration(
        (performance.now() - started) / 1000,
      )

      setBusy(false)
    }
  }

  const metricCards = [
    {
      label: 'Agent executions',
      value: result?.metrics.agent_executions,
    },
    {
      label: 'Successful executions',
      value: result?.metrics.successful_executions,
    },
    {
      label: 'Failed executions',
      value: result?.metrics.failed_executions,
    },
    {
      label: 'Research tasks',
      value: result?.metrics.research_tasks_completed,
    },
    {
      label: 'Workflow revisions',
      value: result?.metrics.workflow_revisions,
    },
    {
      label: 'Completion tokens',
      value: result?.metrics.total_completion_tokens,
    },
  ]

  return (
    <div className="ao-workspace">

      {/* Architecture banner */}

      <section className="ao-banner">

        <div className="ao-banner-content">

          <div className="ao-eyebrow">
            <Network size={15} />
            DISTRIBUTED RESEARCH INTELLIGENCE
          </div>

          <h2>Six agents. One intelligence.</h2>

          <p>
            Explore the autonomous research architecture,
            inspect specialised agents and coordinate
            multi-stage research workflows.
          </p>

          <div className="ao-banner-tags">
            <span>
              <Cpu size={14} />
              Local inference
            </span>

            <span>
              <Network size={14} />
              Six agent types
            </span>

            <span>
              <RefreshCw size={14} />
              Conditional revisions
            </span>
          </div>

        </div>

        <div className="ao-banner-symbol">
          <div className="ao-symbol-ring ao-symbol-ring-outer" />
          <div className="ao-symbol-ring ao-symbol-ring-inner" />
          <BrainCircuit size={54} strokeWidth={1.2} />
        </div>

      </section>

      {/* Architecture statistics */}

      <div className="ao-stat-grid">

        {[
          {
            label: 'Specialised agents',
            value: '06',
            note: 'Configured architecture',
            icon: Network,
          },
          {
            label: 'Execution model',
            value: 'Graph',
            note: 'Coordinated workflow',
            icon: Layers,
          },
          {
            label: 'Inference',
            value: 'Local',
            note: 'Ollama runtime',
            icon: Cpu,
          },
          {
            label: 'Session state',
            value: busy
              ? 'Running'
              : result
                ? 'Returned'
                : error
                  ? 'Error'
                  : 'Idle',
            note: 'Current workspace request',
            icon: Activity,
          },
        ].map((item) => (
          <div className="ao-stat" key={item.label}>

            <div className="ao-stat-label">
              <item.icon size={17} />
              {item.label}
            </div>

            <strong>{item.value}</strong>

            <span>{item.note}</span>

          </div>
        ))}

      </div>

      {/* Interactive agent network */}

      <div className="ao-network-layout">

        <section className="ao-panel">

          <div className="ao-panel-heading">

            <div>
              <div className="ao-eyebrow">
                ARCHITECTURE MAP
              </div>

              <h3>Agent intelligence network</h3>
            </div>

            <span className="ao-tag">
              Interactive
            </span>

          </div>

          <div className="ao-network">

            <svg
              className="ao-network-lines"
              viewBox="0 0 1000 600"
              preserveAspectRatio="none"
              aria-hidden="true"
            >
              {[
                [250, 96],
                [750, 96],
                [870, 300],
                [750, 504],
                [250, 504],
                [130, 300],
              ].map(([x, y], index) => (
                <line
                  key={index}
                  x1="500"
                  y1="300"
                  x2={x}
                  y2={y}
                  className={
                    selectedAgent === agents[index].id
                      ? 'ao-line-selected'
                      : 'ao-line'
                  }
                />
              ))}

              <ellipse
                cx="500"
                cy="300"
                rx="220"
                ry="160"
                className="ao-network-orbit"
              />

              <ellipse
                cx="500"
                cy="300"
                rx="310"
                ry="215"
                className="ao-network-orbit"
              />

            </svg>

            <div className="ao-core">

              <BrainCircuit size={35} strokeWidth={1.4} />

              <strong>ATLAS</strong>

              <span>ORCHESTRATOR</span>

            </div>

            {agents.map((agent, index) => (
              <button
                type="button"
                key={agent.id}
                onClick={() => setSelectedAgent(agent.id)}
                aria-pressed={selectedAgent === agent.id}
                className={
                  `ao-node ao-node-${index + 1} ${
                    selectedAgent === agent.id
                      ? 'ao-node-selected'
                      : ''
                  }`
                }
                style={{
                  borderColor:
                    selectedAgent === agent.id
                      ? agent.color
                      : undefined,
                }}
              >

                <agent.icon
                  size={23}
                  color={agent.color}
                />

                <span>AGENT {agent.number}</span>

                <strong>{agent.name}</strong>

              </button>
            ))}

          </div>

          <div className="ao-network-caption">

            <span className="ao-indicator" />

            Architecture visualisation — not live agent telemetry

          </div>

        </section>

        {/* Selected agent inspector */}

        <section className="ao-panel ao-inspector">

          <div className="ao-eyebrow">
            AGENT INSPECTOR
          </div>

          <div
            className="ao-inspector-icon"
            style={{ color: activeAgent.color }}
          >
            <ActiveIcon size={36} strokeWidth={1.5} />
          </div>

          <div className="ao-agent-number">
            AGENT {activeAgent.number}
          </div>

          <h3>{activeAgent.name}</h3>

          <div
            className="ao-agent-role"
            style={{ color: activeAgent.color }}
          >
            {activeAgent.role}
          </div>

          <p>{activeAgent.description}</p>

          <div className="ao-inspector-divider" />

          <h4>Core responsibilities</h4>

          <div className="ao-responsibilities">

            {activeAgent.responsibilities.map((item) => (
              <div key={item}>
                <CheckCircle
                  size={16}
                  color={activeAgent.color}
                />
                <span>{item}</span>
              </div>
            ))}

          </div>

          <div className="ao-inspector-footer">
            <Cpu size={15} />
            Shared local language model
          </div>

        </section>

      </div>

      {/* Workflow architecture */}

      <section className="ao-panel">

        <div className="ao-panel-heading">
          <div>
            <div className="ao-eyebrow">
              EXECUTION ARCHITECTURE
            </div>

            <h3>Research workflow pipeline</h3>
          </div>
        </div>

        <div className="ao-pipeline">

          {agents.map((agent, index) => (
            <div className="ao-pipeline-step" key={agent.id}>

              <button
                type="button"
                className="ao-pipeline-card"
                onClick={() => setSelectedAgent(agent.id)}
              >
                <agent.icon
                  size={22}
                  color={agent.color}
                />

                <span>STAGE {agent.number}</span>

                <strong>{agent.name}</strong>

              </button>

              {index !== agents.length - 1 && (
                <ArrowRight
                  size={18}
                  className="ao-pipeline-arrow"
                />
              )}

            </div>
          ))}

        </div>

        <div className="ao-revision-note">

          <RefreshCw size={19} />

          <div>
            <strong>Conditional revision mechanism</strong>

            <p>
              The workflow can revisit earlier research
              stages when revisions are required, subject
              to configured execution limits.
            </p>
          </div>

        </div>

      </section>

      {/* Workflow execution controls */}

      <section className="ao-panel">

        <div className="ao-panel-heading">
          <div>
            <div className="ao-eyebrow">
              WORKFLOW COMMAND
            </div>

            <h3>Execute multi-agent research</h3>
          </div>

          <Zap size={22} color="#818cf8" />
        </div>

        <div className="ao-execution-grid">

          <div className="ao-execution-main">

            <label htmlFor="ao-objective">
              Research objective
            </label>

            <textarea
              id="ao-objective"
              value={objective}
              disabled={busy}
              maxLength={4000}
              placeholder="Define the research objective for the autonomous agent network..."
              onChange={(event) =>
                setObjective(event.target.value)
              }
            />

            <div className="ao-character-count">
              {objective.length} / 4000 characters
            </div>

            <div className="ao-controls-grid">

              <div className="ao-control">

                <label htmlFor="ao-model">
                  Language model
                </label>

                <select
                  id="ao-model"
                  value={model}
                  disabled={busy}
                  onChange={(event) =>
                    setModel(event.target.value as Model)
                  }
                >
                  <option value="light">
                    Llama 3.2 1B — Lightweight
                  </option>

                  <option value="primary">
                    Llama 3.2 3B — Primary
                  </option>
                </select>

              </div>

              <div className="ao-control">

                <label htmlFor="ao-depth">
                  Research depth
                </label>

                <select
                  id="ao-depth"
                  value={depth}
                  disabled={busy}
                  onChange={(event) =>
                    setDepth(event.target.value as Depth)
                  }
                >
                  <option value="quick">Quick</option>
                  <option value="standard">Standard</option>
                  <option value="deep">Deep</option>
                </select>

              </div>

              <div className="ao-control">

                <label htmlFor="ao-revisions">
                  Maximum revisions
                </label>

                <select
                  id="ao-revisions"
                  value={revisions}
                  disabled={busy}
                  onChange={(event) =>
                    setRevisions(Number(event.target.value))
                  }
                >
                  <option value={0}>0 — Disabled</option>
                  <option value={1}>1 revision</option>
                  <option value={2}>2 revisions</option>
                </select>

              </div>

            </div>

            <label className="ao-confirmation">

              <input
                type="checkbox"
                checked={confirmed}
                disabled={busy}
                onChange={(event) =>
                  setConfirmed(event.target.checked)
                }
              />

              <span>
                I understand that multi-agent research
                requires multiple local inference operations
                and may take several minutes.
              </span>

            </label>

            <button
              type="button"
              className="ao-launch-button"
              disabled={
                busy ||
                !confirmed ||
                objective.trim().length < 5
              }
              onClick={executeWorkflow}
            >

              {busy
                ? <RefreshCw
                    size={19}
                    className="ao-spin"
                  />
                : <Play size={19} />
              }

              {busy
                ? 'Workflow executing...'
                : 'Launch autonomous workflow'
              }

            </button>

          </div>

          <aside className="ao-policy">

            <ShieldCheck size={25} />

            <h4>Execution policy</h4>

            <p>
              All model inference is performed locally
              through the configured Ollama runtime.
            </p>

            <div>
              <span>Automatic external search</span>
              <strong>Disabled</strong>
            </div>

            <div>
              <span>Automatic research saving</span>
              <strong>Disabled</strong>
            </div>

            <div>
              <span>Independent verification</span>
              <strong>Not performed</strong>
            </div>

            <p className="ao-policy-note">
              For lower-powered hardware, use the lightweight
              model, quick depth and zero revisions.
            </p>

          </aside>

        </div>

      </section>

      {/* Error state */}

      {error && (
        <div className="ao-error" role="alert">
          <AlertCircle size={21} />
          <div>
            <strong>Workflow request failed</strong>
            <p>{error}</p>
          </div>
        </div>
      )}

      {/* Actual pending state */}

      {busy && (
        <section
          className="ao-panel ao-processing"
          role="status"
        >

          <div className="ao-processing-ring">
            <BrainCircuit size={35} />
          </div>

          <h3>Executing research workflow</h3>

          <p>
            The backend is processing the research request.
            Individual agent progress is not currently
            streamed to this interface.
          </p>

          <span>
            <Clock size={16} />
            Awaiting backend response
          </span>

        </section>
      )}

      {/* Actual execution results */}

      {result && (
        <section className="ao-panel ao-results">

          <div className="ao-panel-heading">

            <div>

              <div className="ao-eyebrow">
                WORKFLOW RESPONSE
              </div>

              <h3>
                {typeof result.result.title === 'string'
                  ? result.result.title
                  : 'Research workflow report'}
              </h3>

            </div>

            <span className="ao-result-badge">
              <CheckCircle size={16} />
              Response received
            </span>

          </div>

          <div className="ao-result-meta">

            <span>
              <Clock size={16} />
              {duration.toFixed(2)} seconds
            </span>

            <span>
              <Cpu size={16} />
              {result.model}
            </span>

            <span>
              <ShieldCheck size={16} />
              Independently unverified
            </span>

          </div>

          <h4>Execution statistics</h4>

          <div className="ao-metrics">

            {metricCards.map((metric) => (
              <div
                className="ao-metric"
                key={metric.label}
              >

                <span>{metric.label}</span>

                <strong>
                  {typeof metric.value === 'number'
                    ? metric.value
                    : '—'}
                </strong>

              </div>
            ))}

          </div>

          <h4>Research report</h4>

          <div className="ao-report">

            {Object.entries(result.result).map(
              ([key, value]) => (
                <div className="ao-report-field" key={key}>

                  <h4>{formatLabel(key)}</h4>

                  <WorkflowValue value={value} />

                </div>
              ),
            )}

          </div>

          <details className="ao-details">

            <summary>Complete execution metrics</summary>

            <WorkflowValue value={result.metrics} />

          </details>

        </section>
      )}

    </div>
  )
}