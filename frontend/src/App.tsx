import { useEffect, useState } from 'react'
import {
  Activity,
  ArrowDownRight,
  ArrowRight,
  Atom,
  BookOpen,
  BrainCircuit,
  ChevronRight,
  CircleDot,
  Database,
  FileText,
  Fingerprint,
  Globe,
  Layers,
  LayoutDashboard,
  Network,
  Plus,
  RefreshCw,
  Search,
  Settings,
  ShieldCheck,
  Sparkles,
  Terminal,
  Zap,
} from 'lucide-react'

import './App.css'
import ResearchStudio from './pages/ResearchStudio'
import AgentOrchestration from './pages/AgentOrchestration'
import DocumentLibrary from './pages/DocumentLibrary'
import SemanticRetrieval from './pages/SemanticRetrieval'
import AcademicDiscovery from './pages/AcademicDiscovery'
import EvidenceIntelligence from './pages/EvidenceIntelligence'
import ResearchArchive from './pages/ResearchArchive'
import Diagnostics from './pages/Diagnostics'
import Configuration from './pages/Configuration'

type SystemInfo = {
  application: string
  version: string
  primary_model: string
  lightweight_model: string
  embedding_model: string
  embedding_dimensions: number
  agent_count: number
  agents: string[]
  storage: string
  vector_store: string
}

type MemoryStats = {
  total_records: number
  database_size_bytes: number
  schema_version: number
}

type OllamaHealth = {
  service_available: boolean
  model_available: boolean
  configured_model: string
}

const navigation = [
  { name: 'Command Centre', icon: LayoutDashboard },
  { name: 'Research Studio', icon: BrainCircuit },
  { name: 'Agent Orchestration', icon: Network },
  { name: 'Document Library', icon: FileText },
  { name: 'Semantic Retrieval', icon: Search },
  { name: 'Academic Discovery', icon: Globe },
  { name: 'Evidence Intelligence', icon: ShieldCheck },
  { name: 'Research Archive', icon: Database },
]

const agents = [
  {
    name: 'Planner',
    description: 'Research decomposition',
    icon: Layers,
  },
  {
    name: 'Researcher',
    description: 'Knowledge exploration',
    icon: BookOpen,
  },
  {
    name: 'Analyst',
    description: 'Intelligence analysis',
    icon: Activity,
  },
  {
    name: 'Critic',
    description: 'Critical evaluation',
    icon: Fingerprint,
  },
  {
    name: 'Verifier',
    description: 'Internal claim assessment',
    icon: ShieldCheck,
  },
  {
    name: 'Synthesizer',
    description: 'Report synthesis',
    icon: Sparkles,
  },
]

async function fetchData<T>(path: string): Promise<T> {
  const response = await fetch(`/api/v1${path}`)

  if (!response.ok) {
    throw new Error(`Request failed: ${response.status}`)
  }

  return response.json() as Promise<T>
}

function OrbitalCore() {
  return (
    <div className="orbital-system" aria-hidden="true">
      <div className="orbital-glow" />

      <div className="orbit orbit-one">
        <span className="satellite" />
      </div>

      <div className="orbit orbit-two">
        <span className="satellite" />
      </div>

      <div className="orbit orbit-three">
        <span className="satellite" />
      </div>

      <div className="orbit orbit-four" />

      <div className="orbital-core">
        <Atom size={66} strokeWidth={0.8} />
      </div>

      <div className="orbital-label label-top">
        NEURAL CORE
      </div>

      <div className="orbital-label label-bottom">
        ATLAS / INTELLIGENCE ENGINE
      </div>
    </div>
  )
}

function App() {
  const [activePage, setActivePage] =
    useState('Command Centre')

  const [system, setSystem] =
    useState<SystemInfo | null>(null)

  const [memory, setMemory] =
    useState<MemoryStats | null>(null)

  const [ollama, setOllama] =
    useState<OllamaHealth | null>(null)

  const [documentCount, setDocumentCount] =
    useState<number | null>(null)

  const [connected, setConnected] = useState(false)
  const [loading, setLoading] = useState(true)

  const [lastSync, setLastSync] = useState('—')

  async function refreshSystem() {
    setLoading(true)

    const results = await Promise.allSettled([
      fetchData<SystemInfo>('/system/info'),
      fetchData<MemoryStats>('/memory/stats'),
      fetchData<OllamaHealth>('/system/ollama'),
      fetchData<{ total_documents: number }>(
        '/documents',
      ),
    ])

    const [systemResult, memoryResult,
      ollamaResult, documentsResult] = results

    if (systemResult.status === 'fulfilled') {
      setSystem(systemResult.value)
      setConnected(true)
    } else {
      setSystem(null)
      setConnected(false)
    }

    setMemory(
      memoryResult.status === 'fulfilled'
        ? memoryResult.value
        : null,
    )

    setOllama(
      ollamaResult.status === 'fulfilled'
        ? ollamaResult.value
        : null,
    )

    setDocumentCount(
      documentsResult.status === 'fulfilled'
        ? documentsResult.value.total_documents
        : null,
    )

    setLastSync(new Date().toLocaleTimeString())
    setLoading(false)
  }

  useEffect(() => {
    const task = window.setTimeout(() => {
      void refreshSystem()
    }, 0)

    return () => window.clearTimeout(task)
  }, [])

  const metrics = [
    {
      label: 'Research records',
      value: memory?.total_records ?? '—',
      description: 'Persistent intelligence',
      icon: Database,
    },
    {
      label: 'Documents',
      value: documentCount ?? '—',
      description: 'Registered knowledge',
      icon: FileText,
    },
    {
      label: 'Research agents',
      value: system?.agent_count ?? '—',
      description: 'Intelligence pipeline',
      icon: BrainCircuit,
    },
    {
      label: 'Embedding dimensions',
      value: system?.embedding_dimensions ?? '—',
      description: 'Semantic vector space',
      icon: Network,
    },
  ]

  const tools = [
    {
      title: 'Research Studio',
      description:
        'Generate structured analysis and multi-agent research reports.',
      icon: BrainCircuit,
      number: '01',
    },
    {
      title: 'Document Library',
      description:
        'Manage research documents and your local knowledge collection.',
      icon: FileText,
      number: '02',
    },
    {
      title: 'Academic Discovery',
      description:
        'Explore scholarly publications through arXiv and Crossref.',
      icon: Globe,
      number: '03',
    },
    {
      title: 'Evidence Intelligence',
      description:
        'Assess claims with traceable quotations and source references.',
      icon: ShieldCheck,
      number: '04',
    },
  ]

  return (
    <div className="atlas-shell">

      <aside className="sidebar">

        <div className="brand">
          <div className="brand-symbol">
            <svg viewBox="0 0 48 48">
              <path d="M24 5 L43 41 L24 31 L5 41 Z" />
              <path d="M24 5 V31 M13 26 H35" />
            </svg>
          </div>

          <div>
            <div className="brand-name">ATLAS</div>
            <div className="brand-caption">
              INTELLIGENCE SYSTEM
            </div>
          </div>
        </div>

        <div className="workspace-label">
          RESEARCH WORKSPACE
        </div>

        <nav className="navigation">
          {navigation.map(({ name, icon: Icon }) => (
            <button
              key={name}
              className={
                activePage === name
                  ? 'nav-item active'
                  : 'nav-item'
              }
              onClick={() => setActivePage(name)}
            >
              <Icon size={18} strokeWidth={1.6} />
              <span>{name}</span>
              {activePage === name && (
                <ChevronRight size={14} />
              )}
            </button>
          ))}
        </nav>

        <div className="workspace-label system-label">
          SYSTEM
        </div>

        <button
          className={
            activePage === 'Diagnostics'
              ? 'nav-item active'
              : 'nav-item'
          }
          onClick={() => setActivePage('Diagnostics')}
        >
          <Activity size={18} />
          <span>Diagnostics</span>
        </button>

        <button
          className={
            activePage === 'Configuration'
              ? 'nav-item active'
              : 'nav-item'
          }
          onClick={() => setActivePage('Configuration')}
        >
          <Settings size={18} />
          <span>Configuration</span>
        </button>

        <div className="sidebar-bottom">
          <div className="local-status">
            <span
              className={`status-dot ${
                connected ? 'online' : 'offline'
              }`}
            />
            <div>
              <strong>Local workspace</strong>
              <small>
                {connected
                  ? 'Backend connected'
                  : 'Backend unavailable'}
              </small>
            </div>
          </div>

          <div className="sidebar-footer">
            ATLAS AI
            <span>DEV BUILD</span>
          </div>
        </div>

      </aside>

      <main className="main-workspace">

        <header className="topbar">

          <div className="breadcrumb">
            WORKSPACE
            <ChevronRight size={14} />
            <span>{activePage.toUpperCase()}</span>
          </div>

          <div className="topbar-actions">

            <button
              className="icon-button"
              onClick={() => void refreshSystem()}
              title="Refresh system information"
              disabled={loading}
            >
              <RefreshCw
                size={17}
                className={loading ? 'spinning' : ''}
              />
            </button>

            <div className="version-pill">
              <CircleDot size={12} />
              v{system?.version ?? '—'}
            </div>

          </div>

        </header>

        {activePage === 'Command Centre' ? (

          <div className="dashboard-content">

            <div className="page-intro">
              <div>
                <div className="eyebrow">
                  <Zap size={13} />
                  INTELLIGENCE WORKSPACE
                </div>

                <h1>Command Centre</h1>

                <p>
                  Your autonomous research intelligence
                  environment.
                </p>
              </div>

              <div className="environment-label">
                <span className="status-dot online" />
                LOCAL ENVIRONMENT
              </div>
            </div>

            <section className="hero-panel">

              <div className="hero-grid" />

              <div className="hero-content">

                <div className="hero-tag">
                  <Sparkles size={13} />
                  AUTONOMOUS INTELLIGENCE
                </div>

                <h2>
                  Beyond information.
                  <br />
                  <span>Into intelligence.</span>
                </h2>

                <p>
                  Explore knowledge, analyse evidence and
                  orchestrate intelligent research through
                  a unified local AI platform.
                </p>

                <div className="hero-actions">

                  <button
                    className="primary-button"
                    onClick={() =>
                      setActivePage('Research Studio')
                    }
                  >
                    <Plus size={18} />
                    New research
                    <ArrowRight size={16} />
                  </button>

                  <button
                    className="secondary-button"
                    onClick={() =>
                      setActivePage('Document Library')
                    }
                  >
                    Explore library
                  </button>

                </div>

              </div>

              <OrbitalCore />

            </section>

            <section className="metrics-grid">

              {metrics.map(
                ({
                  label,
                  value,
                  description,
                  icon: Icon,
                }) => (
                  <article
                    className="metric-card"
                    key={label}
                  >
                    <div className="metric-header">
                      <span>{label}</span>
                      <div className="metric-icon">
                        <Icon size={18} />
                      </div>
                    </div>

                    <div className="metric-value">
                      {value}
                    </div>

                    <div className="metric-footer">
                      <span className="tiny-dot" />
                      {description}
                    </div>
                  </article>
                ),
              )}

            </section>

            <div className="section-heading">
              <div>
                <h3>Intelligence pipeline</h3>
                <p>
                  Six specialised research agents
                  operating in sequence.
                </p>
              </div>

              <button
                className="text-button"
                onClick={() =>
                  setActivePage('Agent Orchestration')
                }
              >
                Explore architecture
                <ArrowRight size={15} />
              </button>
            </div>

            <section className="pipeline-panel">
              <div className="pipeline">

                {agents.map(
                  ({
                    name,
                    description,
                    icon: Icon,
                  }, index) => (
                    <div
                      className="agent-container"
                      key={name}
                    >
                      <article className="agent-card">
                        <div className="agent-index">
                          NODE 0{index + 1}
                        </div>

                        <div className="agent-icon">
                          <Icon size={23} />
                        </div>

                        <strong>{name}</strong>
                        <small>{description}</small>

                        <div className="agent-ready">
                          <span className="tiny-dot" />
                          Configured
                        </div>
                      </article>

                      {index < agents.length - 1 && (
                        <div className="agent-connector">
                          <ArrowRight size={15} />
                        </div>
                      )}
                    </div>
                  ),
                )}

              </div>

              <div className="pipeline-footer">
                <Network size={15} />
                LangGraph sequential orchestration
                <span>
                  Local model inference
                </span>
              </div>
            </section>

            <div className="lower-grid">

              <section className="tools-section">

                <div className="section-heading">
                  <div>
                    <h3>Research modules</h3>
                    <p>
                      Explore the ATLAS intelligence suite.
                    </p>
                  </div>
                </div>

                <div className="tools-grid">

                  {tools.map(
                    ({
                      title,
                      description,
                      icon: Icon,
                      number,
                    }) => (
                      <button
                        className="tool-card"
                        key={title}
                        onClick={() =>
                          setActivePage(title)
                        }
                      >
                        <div className="tool-header">
                          <div className="tool-icon">
                            <Icon size={22} />
                          </div>
                          <span>{number}</span>
                        </div>

                        <strong>{title}</strong>
                        <p>{description}</p>

                        <ArrowDownRight
                          className="tool-arrow"
                          size={18}
                        />
                      </button>
                    ),
                  )}

                </div>

              </section>

              <section className="telemetry-section">

                <div className="section-heading">
                  <div>
                    <h3>System telemetry</h3>
                    <p>Live local infrastructure.</p>
                  </div>
                  <Activity size={18} />
                </div>

                <div className="telemetry-panel">

                  <div className="telemetry-row">
                    <span>FastAPI backend</span>
                    <strong
                      className={
                        connected ? 'green' : 'red'
                      }
                    >
                      {connected
                        ? 'Connected'
                        : 'Offline'}
                    </strong>
                  </div>

                  <div className="telemetry-row">
                    <span>Ollama service</span>
                    <strong
                      className={
                        ollama?.service_available
                          ? 'green'
                          : 'muted'
                      }
                    >
                      {ollama
                        ? ollama.service_available
                          ? 'Available'
                          : 'Unavailable'
                        : 'Unknown'}
                    </strong>
                  </div>

                  <div className="telemetry-row">
                    <span>Lightweight model</span>
                    <strong>
                      {system?.lightweight_model ?? '—'}
                    </strong>
                  </div>

                  <div className="telemetry-row">
                    <span>Vector engine</span>
                    <strong>
                      {system?.vector_store ?? '—'}
                    </strong>
                  </div>

                  <div className="telemetry-row">
                    <span>Storage engine</span>
                    <strong>
                      {system?.storage ?? '—'}
                    </strong>
                  </div>

                  <div className="telemetry-row">
                    <span>Database size</span>
                    <strong>
                      {memory
                        ? `${(
                            memory.database_size_bytes
                            / 1024
                          ).toFixed(1)} KiB`
                        : '—'}
                    </strong>
                  </div>

                  <div className="telemetry-footer">
                    <Terminal size={14} />
                    Last checked: {lastSync}
                  </div>

                </div>

              </section>

            </div>

          </div>

        ) : (

          <div className="dashboard-content">

            {activePage === "Research Studio" ? <ResearchStudio /> : activePage === "Agent Orchestration" ? <AgentOrchestration /> : activePage === "Document Library" ? <DocumentLibrary /> : activePage === "Semantic Retrieval" ? <SemanticRetrieval /> : activePage === "Academic Discovery" ? <AcademicDiscovery /> : activePage === "Evidence Intelligence" ? <EvidenceIntelligence /> : activePage === "Research Archive" ? <ResearchArchive /> : activePage === "Diagnostics" ? <Diagnostics /> : activePage === "Configuration" ? <Configuration /> : (<section className="module-preview">
              <div className="module-preview-icon">
                <Atom size={48} strokeWidth={1} />
              </div>

              <h2>{activePage}</h2>

              <p>
                This workspace is being implemented
                in the current development milestone.
              </p>

              <button
                className="secondary-button"
                onClick={() =>
                  setActivePage('Command Centre')
                }
              >
                Return to command centre
              </button>

            </section>)}

          </div>

        )}

        <footer className="main-footer">
          <span>
            ATLAS INTELLIGENCE SYSTEM
          </span>

          <span>
            Local-first architecture ·
            Research results independently unverified
          </span>
        </footer>

      </main>

    </div>
  )
}

export default App
