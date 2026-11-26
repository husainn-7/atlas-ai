
import { useEffect, useState, useCallback } from "react";

import {
  Activity,
  Server,
  Brain,
  Database,
  FileText,
  Network,
  RefreshCw,
  CheckCircle2,
  XCircle,
  AlertTriangle,
  Clock,
  Cpu,
  Layers,
  ShieldCheck,
  Terminal,
  Loader2,
  Info,
  Code2,
  HardDrive,
  Zap,
} from "lucide-react";

import "./Diagnostics.css";

type CheckId =
  | "health"
  | "system"
  | "light"
  | "primary"
  | "memory"
  | "documents";

type CheckStatus =
  | "pending"
  | "checking"
  | "healthy"
  | "degraded"
  | "failed";

interface HealthResponse {
  status: string;
  application: string;
  version: string;
  api_version: string;
}

interface SystemInformation {
  application: string;
  description: string;
  version: string;
  primary_model: string;
  lightweight_model: string;
  embedding_model: string;
  embedding_dimensions: number;
  agent_count: number;
  agents: string[];
  storage: string;
  vector_store: string;
  inference_mode: string;
  independently_verified: boolean;
}

interface OllamaHealth {
  service_available: boolean;
  model_available: boolean;
  status: string;
  configured_model: string;
  available_models: string[];
  latency_ms: number;
}

interface MemoryStatistics {
  total_records: number;
  records_by_type: Record<string, number>;
  database_size_bytes: number;
  schema_version: number;
  oldest_record_at: string | null;
  newest_record_at: string | null;
}

interface DocumentSummary {
  document_id: string;
  filename: string;
  file_format: string;
  page_count: number;
  total_words: number;
  total_chunks: number;
  imported_at: string;
}

interface DocumentsResponse {
  documents: DocumentSummary[];
  total_documents: number;
}

interface DiagnosticResult {
  status: CheckStatus;
  latency: number | null;
  checkedAt: string | null;
  data: unknown;
  error: string | null;
}

interface CheckDefinition {
  id: CheckId;
  label: string;
  description: string;
  endpoint: string;
  Icon: typeof Activity;
}

const API = "/api/v1";

const CHECKS: CheckDefinition[] = [
  {
    id: "health",
    label: "FastAPI backend",
    description: "Application liveness and API connectivity",
    endpoint: "/health",
    Icon: Server,
  },
  {
    id: "system",
    label: "System information",
    description: "Application architecture and configuration",
    endpoint: "/system/info",
    Icon: Cpu,
  },
  {
    id: "light",
    label: "Lightweight model",
    description: "Ollama availability and Llama 1B presence",
    endpoint: "/system/ollama?model=light",
    Icon: Brain,
  },
  {
    id: "primary",
    label: "Primary model",
    description: "Ollama availability and primary model presence",
    endpoint: "/system/ollama?model=primary",
    Icon: Brain,
  },
  {
    id: "memory",
    label: "Research memory",
    description: "SQLite accessibility and storage statistics",
    endpoint: "/memory/stats",
    Icon: Database,
  },
  {
    id: "documents",
    label: "Document registry",
    description: "Imported document metadata and chunk statistics",
    endpoint: "/documents",
    Icon: FileText,
  },
];

const CHECK_IDS = CHECKS.map((check) => check.id);

const STATUS_LABELS: Record<CheckStatus, string> = {
  pending: "Not checked",
  checking: "Checking",
  healthy: "Healthy",
  degraded: "Degraded",
  failed: "Failed",
};

function createEmptyResult(): DiagnosticResult {
  return {
    status: "pending",
    latency: null,
    checkedAt: null,
    data: null,
    error: null,
  };
}

function createInitialResults(): Record<
  CheckId,
  DiagnosticResult
> {
  return {
    health: createEmptyResult(),
    system: createEmptyResult(),
    light: createEmptyResult(),
    primary: createEmptyResult(),
    memory: createEmptyResult(),
    documents: createEmptyResult(),
  };
}

function isObject(
  value: unknown,
): value is Record<string, unknown> {
  return (
    typeof value === "object" &&
    value !== null &&
    !Array.isArray(value)
  );
}

function isNumber(value: unknown): value is number {
  return (
    typeof value === "number" &&
    Number.isFinite(value)
  );
}

function evaluateResponse(
  id: CheckId,
  data: unknown,
): CheckStatus {
  if (!isObject(data)) {
    throw new Error("Invalid diagnostic response.");
  }

  if (id === "health") {
    if (
      typeof data.status !== "string" ||
      typeof data.application !== "string" ||
      typeof data.version !== "string"
    ) {
      throw new Error("Invalid health response.");
    }

    return data.status === "healthy"
      ? "healthy"
      : "degraded";
  }

  if (id === "light" || id === "primary") {
    if (
      typeof data.service_available !== "boolean" ||
      typeof data.model_available !== "boolean" ||
      typeof data.configured_model !== "string" ||
      !Array.isArray(data.available_models) ||
      !isNumber(data.latency_ms)
    ) {
      throw new Error("Invalid Ollama health response.");
    }

    if (!data.service_available) {
      return "failed";
    }

    return data.model_available &&
      data.status === "operational"
      ? "healthy"
      : "degraded";
  }

  if (id === "system") {
    if (
      typeof data.application !== "string" ||
      typeof data.version !== "string" ||
      typeof data.primary_model !== "string" ||
      typeof data.lightweight_model !== "string" ||
      typeof data.embedding_model !== "string" ||
      !isNumber(data.embedding_dimensions) ||
      !isNumber(data.agent_count) ||
      !Array.isArray(data.agents)
    ) {
      throw new Error("Invalid system information response.");
    }

    return "healthy";
  }

  if (id === "memory") {
    if (
      !isNumber(data.total_records) ||
      !isNumber(data.database_size_bytes) ||
      !isNumber(data.schema_version) ||
      !isObject(data.records_by_type)
    ) {
      throw new Error("Invalid memory statistics response.");
    }

    return "healthy";
  }

  if (id === "documents") {
    if (
      !Array.isArray(data.documents) ||
      !isNumber(data.total_documents)
    ) {
      throw new Error("Invalid document registry response.");
    }

    return "healthy";
  }

  return "degraded";
}

function formatBytes(value: number): string {
  if (value < 1024) return `${value} B`;

  if (value < 1024 * 1024) {
    return `${(value / 1024).toFixed(1)} KiB`;
  }

  return `${(value / (1024 * 1024)).toFixed(2)} MiB`;
}

function formatLatency(value: number | null): string {
  if (value === null) return "—";

  return `${value.toFixed(2)} ms`;
}

function formatTime(value: string | null): string {
  if (!value) return "Not checked";

  return new Date(value).toLocaleTimeString("en-GB", {
    hour12: false,
  });
}

function formatDate(value: string | null): string {
  if (!value) return "—";

  return new Date(value).toLocaleString("en-GB");
}

function humanize(value: string): string {
  const text = value.replace(/_/g, " ");

  return text.charAt(0).toUpperCase() + text.slice(1);
}

async function executeCheck(
  definition: CheckDefinition,
  externalSignal?: AbortSignal,
): Promise<DiagnosticResult> {
  const controller = new AbortController();

  const abortRequest = () => controller.abort();

  externalSignal?.addEventListener(
    "abort",
    abortRequest,
    { once: true },
  );

  if (externalSignal?.aborted) {
    controller.abort();
  }

  const timeout = window.setTimeout(
    () => controller.abort(),
    15000,
  );

  const startedAt = performance.now();

  try {
    const response = await fetch(
      `${API}${definition.endpoint}`,
      {
        method: "GET",
        cache: "no-store",
        signal: controller.signal,
      },
    );

    const data: unknown = await response.json();

    if (!response.ok) {
      const detail =
        isObject(data) &&
        typeof data.detail === "string"
          ? data.detail
          : `HTTP ${response.status}`;

      throw new Error(detail);
    }

    const status = evaluateResponse(
      definition.id,
      data,
    );

    return {
      status,
      latency: performance.now() - startedAt,
      checkedAt: new Date().toISOString(),
      data,
      error: null,
    };
  } catch (error) {
    return {
      status: "failed",
      latency: performance.now() - startedAt,
      checkedAt: new Date().toISOString(),
      data: null,
      error:
        controller.signal.aborted
          ? "Diagnostic request cancelled or timed out."
          : error instanceof Error
            ? error.message
            : "Diagnostic request failed.",
    };
  } finally {
    window.clearTimeout(timeout);

    externalSignal?.removeEventListener(
      "abort",
      abortRequest,
    );
  }
}

function StatusIndicator({
  status,
}: {
  status: CheckStatus;
}) {
  return (
    <span
      className={`dg-status dg-status-${status}`}
    >
      {status === "healthy" ? (
        <CheckCircle2 size={13} />
      ) : status === "failed" ? (
        <XCircle size={13} />
      ) : status === "degraded" ? (
        <AlertTriangle size={13} />
      ) : status === "checking" ? (
        <Loader2
          size={13}
          className="dg-spinner"
        />
      ) : (
        <Clock size={13} />
      )}

      {STATUS_LABELS[status]}
    </span>
  );
}

function Metric({
  label,
  value,
}: {
  label: string;
  value: string | number;
}) {
  return (
    <div className="dg-detail-metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function ModelPanel({
  title,
  data,
  result,
}: {
  title: string;
  data: OllamaHealth | null;
  result: DiagnosticResult;
}) {
  return (
    <article className="dg-panel dg-model-panel">
      <div className="dg-panel-heading">
        <div className="dg-heading-icon">
          <Brain size={20} />
        </div>

        <div className="dg-heading-text">
          <h2>{title}</h2>
          <p>Local model availability</p>
        </div>

        <StatusIndicator status={result.status} />
      </div>

      {data ? (
        <>
          <div className="dg-model-name">
            <span>CONFIGURED MODEL</span>
            <strong>{data.configured_model}</strong>
          </div>

          <div className="dg-detail-grid">
            <Metric
              label="Ollama service"
              value={
                data.service_available
                  ? "Available"
                  : "Unavailable"
              }
            />

            <Metric
              label="Model installed"
              value={
                data.model_available
                  ? "Yes"
                  : "No"
              }
            />

            <Metric
              label="Service latency"
              value={formatLatency(data.latency_ms)}
            />

            <Metric
              label="Browser API latency"
              value={formatLatency(result.latency)}
            />
          </div>

          <div className="dg-installed-models">
            <h3>Available models</h3>

            {data.available_models.length === 0 ? (
              <p className="dg-muted">
                No installed models reported.
              </p>
            ) : (
              data.available_models.map((name) => (
                <div
                  key={name}
                  className="dg-installed-model"
                >
                  <Cpu size={14} />
                  <span>{name}</span>

                  {name === data.configured_model && (
                    <span className="dg-configured-label">
                      Configured
                    </span>
                  )}
                </div>
              ))
            )}
          </div>
        </>
      ) : (
        <div className="dg-placeholder">
          Model information unavailable.
        </div>
      )}
    </article>
  );
}

export default function Diagnostics() {
  const [results, setResults] = useState(
    createInitialResults,
  );

  const [running, setRunning] = useState<
    CheckId | "all" | null
  >(null);

  const [lastSuiteRun, setLastSuiteRun] =
    useState<string | null>(null);

  const [suiteDuration, setSuiteDuration] =
    useState<number | null>(null);

  const [expandedCheck, setExpandedCheck] =
    useState<CheckId | null>(null);

  const runDiagnostics = useCallback(
    async (
      target: CheckId | "all",
      signal?: AbortSignal,
    ) => {
      const selectedChecks =
        target === "all"
          ? CHECKS
          : CHECKS.filter(
              (check) => check.id === target,
            );

      const startedAt = performance.now();

      setRunning(target);

      setResults((previous) => {
        const updated = { ...previous };

        for (const definition of selectedChecks) {
          updated[definition.id] = {
            ...previous[definition.id],
            status: "checking",
            error: null,
          };
        }

        return updated;
      });

      try {
        const completed = await Promise.all(
          selectedChecks.map(async (definition) => {
            const result = await executeCheck(
              definition,
              signal,
            );

            return {
              id: definition.id,
              result,
            };
          }),
        );

        if (signal?.aborted) return;

        setResults((previous) => {
          const updated = { ...previous };

          for (const item of completed) {
            updated[item.id] = item.result;
          }

          return updated;
        });

        if (target === "all") {
          setLastSuiteRun(new Date().toISOString());

          setSuiteDuration(
            performance.now() - startedAt,
          );
        }
      } finally {
        if (!signal?.aborted) {
          setRunning(null);
        }
      }
    },
    [],
  );

  useEffect(() => {
    const controller = new AbortController();

    // Defer the initial check until after mounting.
    const task = window.setTimeout(() => {
      void runDiagnostics(
        "all",
        controller.signal,
      );
    }, 0);

    return () => {
      window.clearTimeout(task);
      controller.abort();
    };
  }, [runDiagnostics]);

  function getData<T>(id: CheckId): T | null {
    const result = results[id];

    if (
      result.status === "failed" &&
      result.data === null
    ) {
      return null;
    }

    return result.data as T | null;
  }

  const health = getData<HealthResponse>("health");

  const system =
    getData<SystemInformation>("system");

  const light =
    getData<OllamaHealth>("light");

  const primary =
    getData<OllamaHealth>("primary");

  const memory =
    getData<MemoryStatistics>("memory");

  const documents =
    getData<DocumentsResponse>("documents");

  const healthyCount = CHECK_IDS.filter(
    (id) => results[id].status === "healthy",
  ).length;

  const failedCount = CHECK_IDS.filter(
    (id) => results[id].status === "failed",
  ).length;

  const degradedCount = CHECK_IDS.filter(
    (id) => results[id].status === "degraded",
  ).length;

  const measuredLatencies = CHECK_IDS.map(
    (id) => results[id].latency,
  ).filter(
    (value): value is number =>
      value !== null,
  );

  const averageLatency =
    measuredLatencies.length > 0
      ? measuredLatencies.reduce(
          (sum, value) => sum + value,
          0,
        ) / measuredLatencies.length
      : null;

  const maxLatency = Math.max(
    1,
    ...measuredLatencies,
  );

  const totalPages =
    documents?.documents.reduce(
      (sum, document) =>
        sum + document.page_count,
      0,
    ) ?? 0;

  const totalWords =
    documents?.documents.reduce(
      (sum, document) =>
        sum + document.total_words,
      0,
    ) ?? 0;

  const totalChunks =
    documents?.documents.reduce(
      (sum, document) =>
        sum + document.total_chunks,
      0,
    ) ?? 0;

  let overallLabel = "Awaiting diagnostics";
  let overallTone = "neutral";

  if (running) {
    overallLabel = "Diagnostics in progress";
  } else if (failedCount > 0) {
    overallLabel = "Service issues detected";
    overallTone = "negative";
  } else if (degradedCount > 0) {
    overallLabel = "Partially operational";
    overallTone = "warning";
  } else if (healthyCount === CHECKS.length) {
    overallLabel = "All checks healthy";
    overallTone = "positive";
  }

  return (
    <div className="dg-workspace">
      <header className="dg-header">
        <div>
          <div className="dg-eyebrow">
            <Activity size={15} />
            SYSTEM OBSERVABILITY
          </div>

          <h1>Diagnostics</h1>

          <p>
            Monitor service connectivity, local model
            availability, research storage and
            application configuration.
          </p>
        </div>

        <button
          type="button"
          className="dg-button dg-primary"
          disabled={running !== null}
          onClick={() => {
            void runDiagnostics("all");
          }}
        >
          <RefreshCw
            size={16}
            className={
              running ? "dg-spinner" : ""
            }
          />

          {running
            ? "Checking services..."
            : "Run all diagnostics"}
        </button>
      </header>

      <section
        className={`dg-health-banner dg-tone-${overallTone}`}
        aria-live="polite"
      >
        <div className="dg-health-icon">
          {running ? (
            <Loader2
              size={30}
              className="dg-spinner"
            />
          ) : failedCount > 0 ? (
            <AlertTriangle size={30} />
          ) : (
            <Activity size={30} />
          )}
        </div>

        <div className="dg-health-description">
          <span>SYSTEM HEALTH</span>

          <h2>{overallLabel}</h2>

          <p>
            {healthyCount} of {CHECKS.length} diagnostic
            endpoints report healthy status.
          </p>
        </div>

        <div className="dg-last-checked">
          <span>Last full diagnostic run</span>

          <strong>
            {formatTime(lastSuiteRun)}
          </strong>
        </div>
      </section>

      <div className="dg-stats-grid">
        <div className="dg-stat">
          <CheckCircle2
            size={20}
            className="dg-green"
          />

          <span>Healthy checks</span>

          <strong>
            {healthyCount}/{CHECKS.length}
          </strong>
        </div>

        <div className="dg-stat">
          <AlertTriangle
            size={20}
            className="dg-amber"
          />

          <span>Service issues</span>

          <strong>
            {failedCount + degradedCount}
          </strong>
        </div>

        <div className="dg-stat">
          <Zap size={20} />

          <span>Average API latency</span>

          <strong className="dg-latency-stat">
            {formatLatency(averageLatency)}
          </strong>
        </div>

        <div className="dg-stat">
          <Clock size={20} />

          <span>Full check duration</span>

          <strong className="dg-latency-stat">
            {formatLatency(suiteDuration)}
          </strong>
        </div>
      </div>

      <section className="dg-panel">
        <div className="dg-panel-heading">
          <div className="dg-heading-icon">
            <Network size={20} />
          </div>

          <div className="dg-heading-text">
            <h2>Service diagnostics</h2>

            <p>
              Inspect individual endpoint responses
              and connectivity measurements.
            </p>
          </div>
        </div>

        <div className="dg-service-list">
          {CHECKS.map((definition) => {
            const result =
              results[definition.id];

            const ServiceIcon = definition.Icon;

            return (
              <article
                className="dg-service-card"
                key={definition.id}
              >
                <div className="dg-service-row">
                  <div className="dg-service-icon">
                    <ServiceIcon size={19} />
                  </div>

                  <div className="dg-service-info">
                    <h3>{definition.label}</h3>
                    <p>{definition.description}</p>
                  </div>

                  <StatusIndicator
                    status={result.status}
                  />

                  <div className="dg-service-latency">
                    <span>Latency</span>

                    <strong>
                      {formatLatency(result.latency)}
                    </strong>
                  </div>

                  <button
                    type="button"
                    className="dg-button dg-small-button"
                    disabled={running !== null}
                    onClick={() => {
                      void runDiagnostics(
                        definition.id,
                      );
                    }}
                  >
                    <RefreshCw size={13} />
                    Recheck
                  </button>
                </div>

                <div className="dg-service-footer">
                  <code>
                    GET {API}{definition.endpoint}
                  </code>

                  <button
                    type="button"
                    className="dg-text-button"
                    aria-expanded={
                      expandedCheck === definition.id
                    }
                    onClick={() =>
                      setExpandedCheck(
                        expandedCheck === definition.id
                          ? null
                          : definition.id,
                      )
                    }
                  >
                    <Code2 size={13} />

                    {expandedCheck === definition.id
                      ? "Hide response"
                      : "View response"}
                  </button>
                </div>

                {result.error && (
                  <div
                    className="dg-inline-error"
                    role="alert"
                  >
                    <AlertTriangle size={15} />
                    {result.error}
                  </div>
                )}

                {expandedCheck === definition.id && (
                  <div className="dg-response">
                    <div className="dg-response-meta">
                      <span>
                        Checked:{" "}
                        {formatDate(result.checkedAt)}
                      </span>
                    </div>

                    <pre>
                      {result.data !== null
                        ? JSON.stringify(
                            result.data,
                            null,
                            2,
                          )
                        : JSON.stringify(
                            {
                              status: result.status,
                              error: result.error,
                            },
                            null,
                            2,
                          )}
                    </pre>
                  </div>
                )}
              </article>
            );
          })}
        </div>
      </section>

      <section className="dg-panel">
        <div className="dg-panel-heading">
          <div className="dg-heading-icon">
            <Zap size={20} />
          </div>

          <div className="dg-heading-text">
            <h2>Endpoint latency</h2>

            <p>
              Latest browser-to-API request measurements.
            </p>
          </div>
        </div>

        <div className="dg-latency-chart">
          {CHECKS.map((definition) => {
            const value =
              results[definition.id].latency;

            return (
              <div
                className="dg-chart-row"
                key={definition.id}
              >
                <span>{definition.label}</span>

                <div className="dg-chart-track">
                  <div
                    className="dg-chart-fill"
                    style={{
                      width: `${
                        value === null
                          ? 0
                          : (value / maxLatency) * 100
                      }%`,
                    }}
                  />
                </div>

                <strong>
                  {formatLatency(value)}
                </strong>
              </div>
            );
          })}
        </div>

        <p className="dg-chart-note">
          Measurements include browser request overhead.
          They are not token-generation or inference
          performance benchmarks.
        </p>
      </section>

      <div className="dg-two-column">
        <ModelPanel
          title="Primary inference model"
          data={primary}
          result={results.primary}
        />

        <ModelPanel
          title="Lightweight inference model"
          data={light}
          result={results.light}
        />
      </div>

      <div className="dg-two-column">
        <section className="dg-panel">
          <div className="dg-panel-heading">
            <div className="dg-heading-icon">
              <Database size={20} />
            </div>

            <div className="dg-heading-text">
              <h2>Research storage</h2>

              <p>Persistent SQLite research memory</p>
            </div>

            <StatusIndicator
              status={results.memory.status}
            />
          </div>

          {memory ? (
            <>
              <div className="dg-detail-grid">
                <Metric
                  label="Storage engine"
                  value={system?.storage ?? "SQLite"}
                />

                <Metric
                  label="Total records"
                  value={memory.total_records}
                />

                <Metric
                  label="Database size"
                  value={formatBytes(
                    memory.database_size_bytes,
                  )}
                />

                <Metric
                  label="Schema version"
                  value={memory.schema_version}
                />
              </div>

              <div className="dg-information-list">
                {Object.entries(
                  memory.records_by_type,
                ).map(([type, count]) => (
                  <div key={type}>
                    <span>{humanize(type)}</span>
                    <strong>{count}</strong>
                  </div>
                ))}
              </div>

              <p className="dg-muted dg-bottom-note">
                Accessibility check only. A full database
                integrity scan is not performed.
              </p>
            </>
          ) : (
            <div className="dg-placeholder">
              Research storage information unavailable.
            </div>
          )}
        </section>

        <section className="dg-panel">
          <div className="dg-panel-heading">
            <div className="dg-heading-icon">
              <HardDrive size={20} />
            </div>

            <div className="dg-heading-text">
              <h2>Document registry</h2>

              <p>Imported documents and stored chunks</p>
            </div>

            <StatusIndicator
              status={results.documents.status}
            />
          </div>

          {documents ? (
            <>
              <div className="dg-detail-grid">
                <Metric
                  label="Imported documents"
                  value={documents.total_documents}
                />

                <Metric
                  label="Document pages"
                  value={totalPages}
                />

                <Metric
                  label="Extracted words"
                  value={totalWords}
                />

                <Metric
                  label="Stored document chunks"
                  value={totalChunks}
                />
              </div>

              <div className="dg-document-list">
                {documents.documents.length === 0 ? (
                  <p className="dg-muted">
                    No imported documents.
                  </p>
                ) : (
                  documents.documents.map(
                    (document) => (
                      <div
                        className="dg-document-row"
                        key={document.document_id}
                      >
                        <FileText size={17} />

                        <div>
                          <strong>
                            {document.filename}
                          </strong>

                          <span>
                            {document.file_format.toUpperCase()}
                            {" · "}
                            {document.page_count} pages
                            {" · "}
                            {document.total_chunks} chunks
                          </span>
                        </div>
                      </div>
                    ),
                  )
                )}
              </div>

              <p className="dg-muted dg-bottom-note">
                Registry chunk counts do not establish
                FAISS index freshness.
              </p>
            </>
          ) : (
            <div className="dg-placeholder">
              Document information unavailable.
            </div>
          )}
        </section>
      </div>

      <section className="dg-panel">
        <div className="dg-panel-heading">
          <div className="dg-heading-icon">
            <Layers size={20} />
          </div>

          <div className="dg-heading-text">
            <h2>System architecture</h2>

            <p>
              Configured application components
              reported by the backend.
            </p>
          </div>
        </div>

        {system ? (
          <>
            <div className='dg-architecture-v2'>
              <div className='dg-architecture-node'>
                <Terminal size={25} />
                <strong>React frontend</strong>
                <span>Browser workspace</span>
              </div>
              <div className='dg-vertical-link' />
              <div className='dg-architecture-node dg-backend-node'>
                <Server size={25} />
                <strong>FastAPI backend</strong>
                <span>API {health?.api_version ?? 'v1'} - Research orchestration</span>
              </div>
              <div className='dg-branch-lines'><span /><span /><span /></div>
              <div className='dg-architecture-services'>
                <div className='dg-architecture-node'>
                  <Brain size={25} />
                  <strong>Ollama</strong>
                  <span>Local inference</span>
                </div>
                <div className='dg-architecture-node'>
                  <Database size={25} />
                  <strong>{system.storage}</strong>
                  <span>Research memory</span>
                </div>
                <div className='dg-architecture-node'>
                  <Layers size={25} />
                  <strong>{system.vector_store}</strong>
                  <span>Vector retrieval</span>
                </div>
              </div>
            </div>

            <div className="dg-detail-grid dg-system-grid">
              <Metric
                label="Application"
                value={system.application}
              />

              <Metric
                label="Application version"
                value={`v${system.version}`}
              />

              <Metric
                label="Inference mode"
                value={humanize(system.inference_mode)}
              />

              <Metric
                label="Vector store"
                value={system.vector_store}
              />

              <Metric
                label="Embedding model"
                value={system.embedding_model}
              />

              <Metric
                label="Embedding dimensions"
                value={system.embedding_dimensions}
              />
            </div>

            <div className="dg-agents">
              <h3>
                Configured research agents
                <span>{system.agent_count}</span>
              </h3>

              <div className="dg-agent-grid">
                {system.agents.map((agent) => (
                  <div
                    key={agent}
                    className="dg-agent"
                  >
                    <Brain size={16} />
                    {humanize(agent)}
                  </div>
                ))}
              </div>

              <p className="dg-muted dg-bottom-note">
                Configuration inventory, not live
                agent execution telemetry.
              </p>
            </div>
          </>
        ) : (
          <div className="dg-placeholder">
            System architecture information unavailable.
          </div>
        )}
      </section>

      <section className="dg-notice">
        <Info size={20} />

        <div>
          <h3>Diagnostic scope</h3>

          <p>
            These checks verify endpoint accessibility,
            reported service status and configuration.
            They do not execute research inference,
            measure CPU or RAM usage, independently
            validate model accuracy, or establish
            complete system integrity.
          </p>
        </div>
      </section>

      <footer className="dg-footer">
        <ShieldCheck size={15} />

        ATLAS AI · Diagnostics · Local system observability
      </footer>
    </div>
  );
}
