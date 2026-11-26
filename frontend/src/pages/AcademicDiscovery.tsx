import { useState } from 'react'
import {
  Globe,
  BookOpen,
  Search,
  FileText,
  Database,
  Clock,
  ShieldCheck,
  ExternalLink,
  AlertCircle,
  CheckCircle,
  RefreshCw,
  Users,
  Calendar,
  Layers,
  Save,
  ChevronDown,
  ChevronUp,
  Filter,
  Network,
  Fingerprint,
  Library,
} from 'lucide-react'

import './AcademicDiscovery.css'

const API = '/api/v1'

type Provider = 'arxiv' | 'crossref'

type ResearchAuthor = {
  name: string
  affiliation: string | null
  orcid: string | null
}

type AcademicSource = {
  source_id: string
  provider: Provider
  provider_id: string
  title: string
  authors: ResearchAuthor[]
  abstract: string | null
  publication_year: number | null
  publication_date: string | null
  source_type: string
  doi: string | null
  arxiv_id: string | null
  url: string
  pdf_url: string | null
  venue: string | null
  citation_count: number | null
  categories: string[]
  retrieved_at: string
  peer_reviewed: boolean | null
  independently_verified: boolean
}

type ProviderResult = {
  provider: Provider
  query: string
  status: string
  sources: AcademicSource[]
  retrieved_count: number
  duration_seconds: number
  warnings: string[]
  error: string | null
}

type AcademicResponse = {
  query: string
  sources: AcademicSource[]
  provider_results: ProviderResult[]
  total_sources: number
  duplicates_removed: number
  duration_seconds: number
  status: 'success' | 'partial_success' | 'failed'
  independently_verified: boolean
}

type SortOrder =
  | 'original'
  | 'newest'
  | 'oldest'
  | 'citations'

const providerInformation = {
  arxiv: {
    name: 'arXiv',
    description:
      'Scientific preprints across artificial intelligence, computer science, mathematics and related disciplines.',
    label: 'Scientific preprint repository',
    color: '#f87171',
    icon: BookOpen,
  },
  crossref: {
    name: 'Crossref',
    description:
      'Scholarly publication metadata, journal articles, conference papers, books and DOI identifiers.',
    label: 'Scholarly metadata database',
    color: '#60a5fa',
    icon: Globe,
  },
}

async function post<T>(
  path: string,
  payload: Record<string, unknown>,
): Promise<T> {
  const response = await fetch(`${API}${path}`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(payload),
  })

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
    .replace(/\b\w/g, (letter) =>
      letter.toUpperCase(),
    )
}

function formatDuration(value: number) {
  return value < 1
    ? `${(value * 1000).toFixed(1)} ms`
    : `${value.toFixed(2)} s`
}

function formatDate(value: string | null) {
  if (!value) return 'Not available'

  const date = new Date(value)

  return Number.isNaN(date.getTime())
    ? value
    : date.toLocaleString()
}

function safeExternalUrl(value: string | null) {
  if (!value) return null

  try {
    const url = new URL(value)

    if (
      url.protocol !== 'https:' ||
      url.username ||
      url.password
    ) {
      return null
    }

    return url.href
  } catch {
    return null
  }
}

function SourceCard({
  source,
  rank,
}: {
  source: AcademicSource
  rank: number
}) {
  const [expanded, setExpanded] = useState(false)
  const [metadata, setMetadata] = useState(false)

  const provider =
    providerInformation[source.provider]

  const ProviderIcon = provider.icon

  const publicationUrl =
    safeExternalUrl(source.url)

  const pdfUrl =
    safeExternalUrl(source.pdf_url)

  const authors = source.authors
    .map((author) => author.name)
    .join(', ')

  return (
    <article className="ad-source-card">

      <div className="ad-source-top">

        <div className="ad-source-rank">
          #{rank}
        </div>

        <span
          className="ad-provider-badge"
          style={{ color: provider.color }}
        >
          <ProviderIcon size={14} />
          {provider.name}
        </span>

        <span className="ad-type-badge">
          {formatLabel(source.source_type)}
        </span>

        {source.publication_year && (
          <span className="ad-year">
            <Calendar size={14} />
            {source.publication_year}
          </span>
        )}

      </div>

      <h3 className="ad-publication-title">
        {source.title}
      </h3>

      <div className="ad-authors">

        <Users size={16} />

        <span>
          {authors || 'Author information unavailable'}
        </span>

      </div>

      {source.venue && (
        <div className="ad-venue">

          <Library size={16} />

          <span>{source.venue}</span>

        </div>
      )}

      <div className="ad-publication-stats">

        <div>

          <span>Citations</span>

          <strong>
            {source.citation_count === null
              ? 'Not available'
              : source.citation_count.toLocaleString()}
          </strong>

        </div>

        <div>

          <span>Publication type</span>

          <strong>
            {formatLabel(source.source_type)}
          </strong>

        </div>

        <div>

          <span>Peer review</span>

          <strong>
            {source.peer_reviewed === null
              ? 'Not established'
              : source.peer_reviewed
                ? 'Reported'
                : 'Not peer reviewed'}
          </strong>

        </div>

      </div>

      <div className="ad-abstract">

        <div className="ad-small-label">
          RESEARCH ABSTRACT
        </div>

        {source.abstract ? (
          <>

            <p>
              {expanded ||
              source.abstract.length <= 500
                ? source.abstract
                : `${source.abstract.slice(0, 500)}...`}
            </p>

            {source.abstract.length > 500 && (
              <button
                type="button"
                className="ad-text-button"
                aria-expanded={expanded}
                onClick={() =>
                  setExpanded(!expanded)
                }
              >

                {expanded
                  ? 'Show less'
                  : 'Read full abstract'}

                {expanded
                  ? <ChevronUp size={15} />
                  : <ChevronDown size={15} />
                }

              </button>
            )}

          </>
        ) : (
          <p className="ad-muted">
            Abstract unavailable from the selected
            academic provider. Only publication
            metadata has been retrieved.
          </p>
        )}

      </div>

      {source.categories.length > 0 && (
        <div className="ad-categories">

          {source.categories.map((category) => (
            <span key={category}>
              {category}
            </span>
          ))}

        </div>
      )}

      {source.doi && (
        <div className="ad-identifier">

          <span>DOI</span>

          <code>{source.doi}</code>

        </div>
      )}

      {source.arxiv_id && (
        <div className="ad-identifier">

          <span>ARXIV ID</span>

          <code>{source.arxiv_id}</code>

        </div>
      )}

      <div className="ad-source-actions">

        {publicationUrl && (
          <a
            className="ad-source-link"
            href={publicationUrl}
            target="_blank"
            rel="noopener noreferrer"
          >

            <ExternalLink size={16} />

            View publication

          </a>
        )}

        {pdfUrl && (
          <a
            className="ad-secondary-button"
            href={pdfUrl}
            target="_blank"
            rel="noopener noreferrer"
          >

            <FileText size={16} />

            Open PDF

          </a>
        )}

        <button
          type="button"
          className="ad-text-button"
          aria-expanded={metadata}
          onClick={() => setMetadata(!metadata)}
        >

          <Fingerprint size={16} />

          Source metadata

          {metadata
            ? <ChevronUp size={15} />
            : <ChevronDown size={15} />
          }

        </button>

      </div>

      {metadata && (
        <div className="ad-metadata">

          {[
            ['Source identifier', source.source_id],
            ['Provider identifier', source.provider_id],
            ['Provider', provider.name],
            ['Publication date',
              source.publication_date || 'Not available'],
            ['Retrieved at',
              formatDate(source.retrieved_at)],
            ['Independent verification',
              source.independently_verified
                ? 'Yes'
                : 'Not performed'],
          ].map(([label, value]) => (
            <div key={label}>

              <span>{label}</span>

              <strong>{value}</strong>

            </div>
          ))}

          {source.authors.length > 0 && (
            <div className="ad-author-details">

              <span>AUTHOR DETAILS</span>

              {source.authors.map((author, index) => (
                <div key={index}>

                  <strong>{author.name}</strong>

                  <p>
                    Affiliation:{' '}
                    {author.affiliation ||
                      'Not available'}
                  </p>

                  <p>
                    ORCID:{' '}
                    {author.orcid ||
                      'Not available'}
                  </p>

                </div>
              ))}

            </div>
          )}

        </div>
      )}

      <div className="ad-source-disclaimer">

        <ShieldCheck size={14} />

        Provider-supplied information.
        Independently unverified.

      </div>

    </article>
  )
}

export default function AcademicDiscovery() {
  const [query, setQuery] = useState('')

  const [providers, setProviders] =
    useState<Provider[]>([
      'arxiv',
      'crossref',
    ])

  const [maxResults, setMaxResults] =
    useState(5)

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

  const [result, setResult] =
    useState<AcademicResponse | null>(null)

  const [providerFilter, setProviderFilter] =
    useState('all')

  const [typeFilter, setTypeFilter] =
    useState('all')

  const [sourceSearch, setSourceSearch] =
    useState('')

  const [abstractOnly, setAbstractOnly] =
    useState(false)

  const [sortOrder, setSortOrder] =
    useState<SortOrder>('original')

  const [elapsed, setElapsed] =
    useState(0)

  const locked = busy || saving

  function toggleProvider(provider: Provider) {
    if (locked) return

    setProviders((current) =>
      current.includes(provider)
        ? current.filter((item) => item !== provider)
        : [...current, provider],
    )

    setConfirmed(false)
  }

  async function searchAcademicSources() {
    if (locked) return

    const validatedQuery = query.trim()

    if (
      validatedQuery.length < 3 ||
      validatedQuery.length > 500
    ) {
      setError(
        'Enter a research query between 3 and 500 characters.',
      )
      return
    }

    if (providers.length === 0) {
      setError(
        'Select at least one academic provider.',
      )
      return
    }

    if (!confirmed) {
      setError(
        'Confirm external academic requests first.',
      )
      return
    }

    setBusy(true)
    setError('')
    setSaved(false)
    setSaveMessage('')
    setResult(null)
    setElapsed(0)
    setConfirmed(false)

    setProviderFilter('all')
    setTypeFilter('all')
    setSourceSearch('')
    setAbstractOnly(false)
    setSortOrder('original')

    const started = performance.now()

    try {
      const data = await post<AcademicResponse>(
        '/research/papers',
        {
          search: {
            query: validatedQuery,
            providers,
            max_results: maxResults,
          },
          confirmed: true,
        },
      )

      setResult(data)

    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Academic discovery failed.',
      )
    } finally {
      setElapsed(
        (performance.now() - started) / 1000,
      )

      setBusy(false)
    }
  }

  async function saveResearch() {
    if (
      !result ||
      locked ||
      saved ||
      result.total_sources === 0
    ) {
      return
    }

    const accepted = window.confirm(
      'Save the complete academic search response in the local ATLAS research archive?\n\nThis includes retrieved publication metadata and available abstracts. The archive is not encrypted by ATLAS.',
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
          record_type: 'academic_search',
          query: result.query,
          payload: result,
          tags: ['academic'],
          confirmed: true,
        },
      )

      setSaved(true)

      setSaveMessage(
        `Academic research saved. Record ID: ${data.record_id}`,
      )

    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Unable to save academic research.',
      )
    } finally {
      setSaving(false)
    }
  }

  const successfulProviders =
    result?.provider_results.filter(
      (item) => item.status === 'success',
    ).length ?? 0

  const publicationTypes = [
    ...new Set(
      result?.sources.map(
        (source) => source.source_type,
      ) ?? [],
    ),
  ]

  const filteredSources = (
    result?.sources ?? []
  )
    .filter((source) => {
      const text = [
        source.title,
        source.abstract || '',
        source.venue || '',
        ...source.authors.map(
          (author) => author.name,
        ),
      ]
        .join(' ')
        .toLowerCase()

      return (
        (
          providerFilter === 'all' ||
          source.provider === providerFilter
        ) &&
        (
          typeFilter === 'all' ||
          source.source_type === typeFilter
        ) &&
        (
          !abstractOnly ||
          Boolean(source.abstract)
        ) &&
        text.includes(
          sourceSearch.trim().toLowerCase(),
        )
      )
    })
    .sort((a, b) => {
      if (sortOrder === 'newest') {
        return (
          (b.publication_year ?? -Infinity) -
          (a.publication_year ?? -Infinity)
        )
      }

      if (sortOrder === 'oldest') {
        return (
          (a.publication_year ?? Infinity) -
          (b.publication_year ?? Infinity)
        )
      }

      if (sortOrder === 'citations') {
        return (
          (b.citation_count ?? -1) -
          (a.citation_count ?? -1)
        )
      }

      return 0
    })

  return (
    <div className="ad-workspace">

      {/* Academic intelligence banner */}

      <section className="ad-banner">

        <div className="ad-banner-content">

          <div className="ad-eyebrow">
            <Globe size={15} />
            GLOBAL ACADEMIC INTELLIGENCE
          </div>

          <h2>Discover the world's research.</h2>

          <p>
            Explore scientific publications,
            discover academic knowledge and build
            research collections using integrated
            scholarly databases.
          </p>

          <div className="ad-banner-tags">

            <span>
              <BookOpen size={14} />
              arXiv integration
            </span>

            <span>
              <Globe size={14} />
              Crossref integration
            </span>

            <span>
              <Network size={14} />
              Unified discovery
            </span>

          </div>

        </div>

        <div className="ad-banner-visual">

          <div className="ad-orbit ad-orbit-one" />

          <div className="ad-orbit ad-orbit-two" />

          <div className="ad-orbit ad-orbit-three" />

          <span className="ad-dot ad-dot-one" />

          <span className="ad-dot ad-dot-two" />

          <Globe size={52} strokeWidth={1.2} />

        </div>

      </section>

      {/* Architecture summary */}

      <div className="ad-stat-grid">

        {[
          {
            label: 'Academic providers',
            value: '02',
            note: 'Configured integrations',
            icon: Network,
          },
          {
            label: 'Discovery engine',
            value: 'Unified',
            note: 'Multi-provider search',
            icon: Search,
          },
          {
            label: 'Source processing',
            value: 'Deduplication',
            note: 'Automatic duplicate handling',
            icon: Layers,
          },
          {
            label: 'AI inference',
            value: 'None',
            note: 'Direct metadata retrieval',
            icon: Database,
          },
        ].map((item) => (
          <div className="ad-stat" key={item.label}>

            <div>
              <item.icon size={17} />
              {item.label}
            </div>

            <strong>{item.value}</strong>

            <span>{item.note}</span>

          </div>
        ))}

      </div>

      {/* Academic search command */}

      <section className="ad-panel">

        <div className="ad-panel-heading">

          <div>

            <div className="ad-eyebrow">
              ACADEMIC SEARCH COMMAND
            </div>

            <h3>Discover research publications</h3>

          </div>

          <Search size={23} />

        </div>

        <label
          className="ad-label"
          htmlFor="ad-query"
        >
          Research topic or search query
        </label>

        <textarea
          id="ad-query"
          className="ad-query"
          value={query}
          disabled={locked}
          maxLength={500}
          placeholder="Explore machine learning, cybersecurity, artificial intelligence or another research topic..."
          onChange={(event) => {
            setQuery(event.target.value)
            setConfirmed(false)
          }}
        />

        <div className="ad-query-footer">

          <span>
            Academic keyword and topic search
          </span>

          <span>
            {query.length} / 500 characters
          </span>

        </div>

        <div className="ad-config-heading">

          <Globe size={18} />

          <h4>Academic data providers</h4>

        </div>

        <div className="ad-provider-grid">

          {(
            ['arxiv', 'crossref'] as Provider[]
          ).map((id) => {
            const provider =
              providerInformation[id]

            const selected =
              providers.includes(id)

            const ProviderIcon =
              provider.icon

            return (
              <button
                type="button"
                key={id}
                disabled={locked}
                aria-pressed={selected}
                className={
                  `ad-provider-card ${
                    selected
                      ? 'ad-provider-selected'
                      : ''
                  }`
                }
                onClick={() =>
                  toggleProvider(id)
                }
              >

                <div
                  className="ad-provider-icon"
                  style={{
                    color: provider.color,
                  }}
                >
                  <ProviderIcon size={30} />
                </div>

                <div className="ad-provider-name">

                  <strong>{provider.name}</strong>

                  <span
                    className={
                      `ad-selection ${
                        selected
                          ? 'ad-selection-active'
                          : ''
                      }`
                    }
                  >
                    {selected
                      ? <CheckCircle size={18} />
                      : <span />
                    }
                  </span>

                </div>

                <span
                  className="ad-provider-label"
                  style={{ color: provider.color }}
                >
                  {provider.label}
                </span>

                <p>
                  {provider.description}
                </p>

              </button>
            )
          })}

        </div>

        <div className="ad-limit-control">

          <div>

            <label htmlFor="ad-limit">
              Maximum combined results
            </label>

            <strong>{maxResults}</strong>

          </div>

          <input
            id="ad-limit"
            type="range"
            min={1}
            max={20}
            step={1}
            value={maxResults}
            disabled={locked}
            onChange={(event) => {
              setMaxResults(
                Number(event.target.value),
              )
              setConfirmed(false)
            }}
          />

          <div className="ad-range-labels">
            <span>1 result</span>
            <span>20 results</span>
          </div>

          <p>
            Final result limit after provider
            aggregation and duplicate removal.
          </p>

        </div>

        <label className="ad-confirmation">

          <input
            type="checkbox"
            checked={confirmed}
            disabled={locked}
            onChange={(event) =>
              setConfirmed(event.target.checked)
            }
          />

          <span>
            I consent to sending this search query
            to the selected external academic
            providers. No local documents are
            included in this request.
          </span>

        </label>

        <button
          type="button"
          className="ad-launch-button"
          disabled={
            locked ||
            query.trim().length < 3 ||
            providers.length === 0 ||
            !confirmed
          }
          onClick={searchAcademicSources}
        >

          {busy
            ? <RefreshCw
                size={19}
                className="ad-spin"
              />
            : <Search size={19} />
          }

          {busy
            ? 'Discovering academic publications...'
            : 'Execute academic discovery'
          }

        </button>

      </section>

      {/* Request errors */}

      {error && (
        <div className="ad-error" role="alert">

          <AlertCircle size={22} />

          <div>

            <strong>Operation unsuccessful</strong>

            <p>{error}</p>

          </div>

        </div>
      )}

      {/* Real request pending state */}

      {busy && (
        <section
          className="ad-panel ad-processing"
          role="status"
        >

          <div className="ad-processing-icon">
            <Globe size={37} />
          </div>

          <h3>Querying academic databases</h3>

          <p>
            ATLAS is requesting publication
            metadata from the selected research
            providers.
          </p>

          <span>

            <Clock size={16} />

            Awaiting provider responses

          </span>

        </section>
      )}

      {/* Academic discovery response */}

      {result && (
        <>

          <section className="ad-panel">

            <div className="ad-panel-heading">

              <div>

                <div className="ad-eyebrow">
                  DISCOVERY INTELLIGENCE
                </div>

                <h3>Academic search results</h3>

              </div>

              <button
                type="button"
                className="ad-secondary-button"
                disabled={
                  locked ||
                  saved ||
                  result.total_sources === 0
                }
                onClick={saveResearch}
              >

                {saving
                  ? <RefreshCw
                      size={17}
                      className="ad-spin"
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
                `ad-result-status ad-status-${result.status}`
              }
            >

              {result.status === 'success'
                ? <CheckCircle size={21} />
                : <AlertCircle size={21} />
              }

              <div>

                <strong>
                  {formatLabel(result.status)}
                </strong>

                <span>

                  {result.status === 'success'
                    ? 'All requested academic providers completed successfully.'
                    : result.status === 'partial_success'
                      ? 'Some providers encountered errors. Available results from successful providers are displayed.'
                      : 'The selected academic providers could not complete the search.'}

                </span>

              </div>

            </div>

            <div className="ad-executed-query">

              <span>EXECUTED QUERY</span>

              <strong>{result.query}</strong>

            </div>

            <div className="ad-metrics-grid">

              {[
                {
                  label: 'Unique publications',
                  value: result.total_sources,
                  icon: Library,
                },
                {
                  label: 'Duplicates removed',
                  value: result.duplicates_removed,
                  icon: Layers,
                },
                {
                  label: 'Successful providers',
                  value:
                    `${successfulProviders}/${result.provider_results.length}`,
                  icon: Network,
                },
                {
                  label: 'Execution duration',
                  value: formatDuration(
                    result.duration_seconds,
                  ),
                  icon: Clock,
                },
              ].map((item) => (
                <div
                  className="ad-metric"
                  key={item.label}
                >

                  <div>

                    <item.icon size={17} />

                    {item.label}

                  </div>

                  <strong>{item.value}</strong>

                </div>
              ))}

            </div>

            <div className="ad-request-meta">

              <Clock size={15} />

              Total request: {formatDuration(elapsed)}

            </div>

            {saveMessage && (
              <div
                className="ad-success"
                role="status"
              >

                <CheckCircle size={20} />

                <span>{saveMessage}</span>

              </div>
            )}

          </section>

          {/* Provider execution telemetry */}

          <section className="ad-panel">

            <div className="ad-panel-heading">

              <div>

                <div className="ad-eyebrow">
                  PROVIDER TELEMETRY
                </div>

                <h3>Academic provider performance</h3>

              </div>

              <Network size={23} />

            </div>

            <div className="ad-provider-results">

              {result.provider_results.map(
                (item) => {
                  const provider =
                    providerInformation[item.provider]

                  const ProviderIcon =
                    provider.icon

                  return (
                    <article
                      className="ad-provider-result"
                      key={item.provider}
                    >

                      <div className="ad-provider-result-top">

                        <div
                          className="ad-provider-icon"
                          style={{
                            color: provider.color,
                          }}
                        >
                          <ProviderIcon size={25} />
                        </div>

                        <div>

                          <strong>{provider.name}</strong>

                          <span>{provider.label}</span>

                        </div>

                        <span
                          className={
                            item.status === 'success'
                              ? 'ad-provider-success'
                              : 'ad-provider-failed'
                          }
                        >

                          {item.status === 'success'
                            ? <CheckCircle size={16} />
                            : <AlertCircle size={16} />
                          }

                          {formatLabel(item.status)}

                        </span>

                      </div>

                      <div className="ad-provider-metrics">

                        <div>

                          <span>Retrieved sources</span>

                          <strong>
                            {item.retrieved_count}
                          </strong>

                        </div>

                        <div>

                          <span>Response duration</span>

                          <strong>
                            {formatDuration(
                              item.duration_seconds,
                            )}
                          </strong>

                        </div>

                      </div>

                      {item.error && (
                        <div className="ad-provider-error">

                          <AlertCircle size={17} />

                          <div>

                            <strong>{item.error}</strong>

                            {item.error.includes('429') && (
                              <p>
                                The provider is rate
                                limiting requests. Avoid
                                repeated immediate retries
                                or search using another
                                provider.
                              </p>
                            )}

                          </div>

                        </div>
                      )}

                      {item.warnings.length > 0 && (
                        <div className="ad-provider-warnings">

                          {item.warnings.map(
                            (warning, index) => (
                              <p key={index}>{warning}</p>
                            ),
                          )}

                        </div>
                      )}

                    </article>
                  )
                },
              )}

            </div>

          </section>

          {/* Publication filtering */}

          <section className="ad-panel">

            <div className="ad-panel-heading">

              <div>

                <div className="ad-eyebrow">
                  SCHOLARLY KNOWLEDGE
                </div>

                <h3>Discovered publications</h3>

              </div>

              <span className="ad-result-count">

                {filteredSources.length}
                {' of '}
                {result.total_sources}

              </span>

            </div>

            <div className="ad-filters">

              <div className="ad-filter-search">

                <Search size={18} />

                <input
                  value={sourceSearch}
                  placeholder="Filter titles, authors or abstracts..."
                  aria-label="Filter academic publications"
                  onChange={(event) =>
                    setSourceSearch(event.target.value)
                  }
                />

              </div>

              <div className="ad-filter-grid">

                <div>

                  <label htmlFor="ad-provider-filter">
                    Provider
                  </label>

                  <select
                    id="ad-provider-filter"
                    value={providerFilter}
                    onChange={(event) =>
                      setProviderFilter(event.target.value)
                    }
                  >

                    <option value="all">
                      All providers
                    </option>

                    <option value="arxiv">
                      arXiv
                    </option>

                    <option value="crossref">
                      Crossref
                    </option>

                  </select>

                </div>

                <div>

                  <label htmlFor="ad-type-filter">
                    Publication type
                  </label>

                  <select
                    id="ad-type-filter"
                    value={typeFilter}
                    onChange={(event) =>
                      setTypeFilter(event.target.value)
                    }
                  >

                    <option value="all">
                      All publication types
                    </option>

                    {publicationTypes.map((type) => (
                      <option key={type} value={type}>

                        {formatLabel(type)}

                      </option>
                    ))}

                  </select>

                </div>

                <div>

                  <label htmlFor="ad-sort">
                    Sort results
                  </label>

                  <select
                    id="ad-sort"
                    value={sortOrder}
                    onChange={(event) =>
                      setSortOrder(
                        event.target.value as SortOrder,
                      )
                    }
                  >

                    <option value="original">
                      Discovery order
                    </option>

                    <option value="newest">
                      Newest first
                    </option>

                    <option value="oldest">
                      Oldest first
                    </option>

                    <option value="citations">
                      Most cited
                    </option>

                  </select>

                </div>

              </div>

              <label className="ad-abstract-filter">

                <input
                  type="checkbox"
                  checked={abstractOnly}
                  onChange={(event) =>
                    setAbstractOnly(event.target.checked)
                  }
                />

                Only publications with abstracts

              </label>

              <button
                type="button"
                className="ad-text-button"
                onClick={() => {
                  setProviderFilter('all')
                  setTypeFilter('all')
                  setSourceSearch('')
                  setAbstractOnly(false)
                  setSortOrder('original')
                }}
              >

                <Filter size={15} />

                Reset filters

              </button>

            </div>

            {filteredSources.length === 0 ? (
              <div className="ad-empty">

                <BookOpen
                  size={44}
                  strokeWidth={1.2}
                />

                <h4>No publications available</h4>

                <p>

                  {result.sources.length === 0
                    ? 'No academic publications were returned by the selected providers.'
                    : 'No publications match the current filters. Adjust or reset the filters to explore the available results.'}

                </p>

              </div>
            ) : (
              <div className="ad-publications">

                {filteredSources.map(
                  (source, index) => (
                    <SourceCard
                      key={source.source_id}
                      source={source}
                      rank={index + 1}
                    />
                  ),
                )}

              </div>
            )}

          </section>

        </>
      )}

      {/* Academic research policy */}

      <section className="ad-policy">

        <ShieldCheck size={26} />

        <div>

          <h4>Responsible academic discovery</h4>

          <p>
            ATLAS retrieves publication information
            from external academic databases.
            Metadata, citation counts and abstracts
            are provider-supplied and may be
            incomplete.
          </p>

          <p>
            Publication discovery does not establish
            peer review, factual accuracy or
            independent verification. Original
            publications should be examined before
            their findings are relied upon.
            Full-text documents are not automatically
            downloaded.
          </p>

        </div>

      </section>

    </div>
  )
}