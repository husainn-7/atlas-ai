
import { useEffect, useState } from "react";
import type { FormEvent } from "react";

import {
  Archive,
  Database,
  Search,
  FileText,
  BookOpen,
  Brain,
  ShieldCheck,
  Layers,
  Clock,
  HardDrive,
  RefreshCw,
  ChevronLeft,
  ChevronRight,
  Download,
  Trash2,
  AlertTriangle,
  CheckCircle2,
  Loader2,
  X,
  Tag,
  Code2,
  Eye,
  FolderOpen,
} from "lucide-react";

import "./ResearchArchive.css";

type RecordType =
  | "structured_answer"
  | "research_report"
  | "academic_search"
  | "grounded_answer"
  | "evidence_assessment";

type SortOrder = "newest" | "oldest";

type ExportFormat = "json" | "markdown";

interface ResearchSummary {
  record_id: string;
  record_type: RecordType;
  title: string;
  query: string;
  tags: string[];
  model_name: string | null;
  application_version: string;
  created_at: string;
  updated_at: string;
  payload_bytes: number;
}

interface ResearchRecord {
  record_id: string;
  record_type: RecordType;
  title: string;
  query: string;
  tags: string[];
  model_name: string | null;
  application_version: string;
  created_at: string;
  updated_at: string;
  payload: Record<string, unknown>;
  independently_verified: boolean;
}

interface MemoryStatistics {
  total_records: number;
  records_by_type: Record<RecordType, number>;
  database_size_bytes: number;
  schema_version: number;
  oldest_record_at: string | null;
  newest_record_at: string | null;
}

interface HistoryResponse {
  records: ResearchSummary[];
  total_matches: number;
  returned_count: number;
  offset: number;
  limit: number;
  duration_seconds: number;
  has_more: boolean;
}

interface HistoryFilters {
  search: string;
  type: RecordType | "all";
  tag: string;
  sort: SortOrder;
}

const API = "/api/v1";

const PAGE_SIZE = 10;

const INITIAL_FILTERS: HistoryFilters = {
  search: "",
  type: "all",
  tag: "",
  sort: "newest",
};

const RECORD_CONFIG = {
  structured_answer: {
    label: "Structured answer",
    Icon: Brain,
    color: "purple",
  },

  research_report: {
    label: "Research report",
    Icon: Layers,
    color: "blue",
  },

  academic_search: {
    label: "Academic search",
    Icon: BookOpen,
    color: "cyan",
  },

  grounded_answer: {
    label: "Grounded answer",
    Icon: FileText,
    color: "amber",
  },

  evidence_assessment: {
    label: "Evidence assessment",
    Icon: ShieldCheck,
    color: "green",
  },
};

const RECORD_TYPES = Object.keys(
  RECORD_CONFIG,
) as RecordType[];

function formatBytes(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`;
  }

  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KiB`;
  }

  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

function formatDate(value: string | null): string {
  if (!value) return "—";

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) {
    return value;
  }

  return date.toLocaleString("en-GB", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
}

function humanize(value: string): string {
  const text = value.replace(/_/g, " ");

  return text.charAt(0).toUpperCase() + text.slice(1);
}

function getErrorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : "An unexpected request error occurred.";
}

async function request<T>(
  path: string,
  method = "GET",
  body?: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch(`${API}${path}`, {
    method,

    headers: body
      ? {
          "Content-Type": "application/json",
        }
      : undefined,

    body: body ? JSON.stringify(body) : undefined,

    signal,
  });

  const text = await response.text();

  let data: unknown;

  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    throw new Error(
      `Backend returned an invalid response (${response.status}).`,
    );
  }

  if (!response.ok) {
    const detail =
      data && typeof data === "object" && "detail" in data
        ? data.detail
        : null;

    throw new Error(
      typeof detail === "string"
        ? detail
        : detail
          ? JSON.stringify(detail)
          : `Request failed (${response.status}).`,
    );
  }

  return data as T;
}

function PayloadValue({
  value,
  depth = 0,
}: {
  value: unknown;
  depth?: number;
}) {
  if (value === null || value === undefined) {
    return <span className="ra-muted">Not available</span>;
  }

  if (typeof value === "boolean") {
    return (
      <span
        className={`ra-value-badge ${
          value ? "ra-value-true" : ""
        }`}
      >
        {value ? "True" : "False"}
      </span>
    );
  }

  if (
    typeof value === "string" ||
    typeof value === "number"
  ) {
    return (
      <span className="ra-payload-text">
        {String(value)}
      </span>
    );
  }

  if (depth >= 6) {
    return (
      <pre className="ra-json">
        {JSON.stringify(value, null, 2)}
      </pre>
    );
  }

  if (Array.isArray(value)) {
    if (value.length === 0) {
      return <span className="ra-muted">No entries</span>;
    }

    return (
      <div className="ra-payload-array">
        {value.map((item, index) => (
          <div
            key={index}
            className="ra-array-entry"
          >
            <span className="ra-array-number">
              {index + 1}
            </span>

            <div className="ra-array-content">
              <PayloadValue
                value={item}
                depth={depth + 1}
              />
            </div>
          </div>
        ))}
      </div>
    );
  }

  if (typeof value === "object") {
    const entries = Object.entries(value);

    if (entries.length === 0) {
      return <span className="ra-muted">No entries</span>;
    }

    return (
      <div className="ra-payload-object">
        {entries.map(([key, item]) => (
          <div
            key={key}
            className="ra-payload-property"
          >
            <span className="ra-property-label">
              {humanize(key)}
            </span>

            <PayloadValue
              value={item}
              depth={depth + 1}
            />
          </div>
        ))}
      </div>
    );
  }

  return <span>{String(value)}</span>;
}

export default function ResearchArchive() {
  const [stats, setStats] =
    useState<MemoryStatistics | null>(null);

  const [history, setHistory] =
    useState<HistoryResponse | null>(null);

  const [draftFilters, setDraftFilters] =
    useState<HistoryFilters>({
      ...INITIAL_FILTERS,
    });

  const [filters, setFilters] =
    useState<HistoryFilters>({
      ...INITIAL_FILTERS,
    });

  const [offset, setOffset] = useState(0);

  const [revision, setRevision] = useState(0);

  const [loadedKey, setLoadedKey] =
    useState("");

  const [historyError, setHistoryError] =
    useState("");

  const [statsError, setStatsError] =
    useState("");

  const [selectedId, setSelectedId] =
    useState<string | null>(null);

  const [record, setRecord] =
    useState<ResearchRecord | null>(null);

  const [recordLoading, setRecordLoading] =
    useState(false);

  const [recordError, setRecordError] =
    useState("");

  const [viewMode, setViewMode] =
    useState<"report" | "json">("report");

  const [exportFormat, setExportFormat] =
    useState<ExportFormat>("json");

  const [exporting, setExporting] =
    useState(false);

  const [deleting, setDeleting] =
    useState(false);

  const [deleteOpen, setDeleteOpen] =
    useState(false);

  const [deleteConfirmed, setDeleteConfirmed] =
    useState(false);

  const [actionError, setActionError] =
    useState("");

  const [actionMessage, setActionMessage] =
    useState("");

  const queryKey = JSON.stringify({
    filters,
    offset,
    revision,
  });

  const loading = loadedKey !== queryKey;

  const actionBusy = exporting || deleting;

  useEffect(() => {
    const controller = new AbortController();

    request<MemoryStatistics>(
      "/memory/stats",
      "GET",
      undefined,
      controller.signal,
    )
      .then((data) => {
        if (!controller.signal.aborted) {
          setStats(data);
          setStatsError("");
        }
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setStatsError(getErrorMessage(error));
        }
      });

    return () => controller.abort();
  }, [revision]);

  useEffect(() => {
    const controller = new AbortController();

    const body: Record<string, unknown> = {
      limit: PAGE_SIZE,
      offset,
      sort_order: filters.sort,
    };

    if (filters.search.trim()) {
      body.search_text = filters.search.trim();
    }

    if (filters.type !== "all") {
      body.record_type = filters.type;
    }

    if (filters.tag.trim()) {
      body.tag = filters.tag.trim();
    }

    request<HistoryResponse>(
      "/memory/history",
      "POST",
      body,
      controller.signal,
    )
      .then((data) => {
        if (!controller.signal.aborted) {
          setHistory(data);
          setHistoryError("");
          setLoadedKey(queryKey);
        }
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setHistory(null);
          setHistoryError(getErrorMessage(error));
          setLoadedKey(queryKey);
        }
      });

    return () => controller.abort();
  }, [filters, offset, revision, queryKey]);

  useEffect(() => {
    if (!selectedId) return;

    const controller = new AbortController();

    request<
      ResearchRecord | { record: ResearchRecord }
    >(
      `/memory/records/${selectedId}`,
      "GET",
      undefined,
      controller.signal,
    )
      .then((data) => {
        if (controller.signal.aborted) return;

        const result =
          "record" in data ? data.record : data;

        if (
          !result ||
          result.record_id !== selectedId ||
          !result.payload ||
          typeof result.payload !== "object"
        ) {
          throw new Error(
            "The backend returned an invalid research record.",
          );
        }

        setRecord(result);
        setRecordError("");
        setRecordLoading(false);
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setRecord(null);
          setRecordError(getErrorMessage(error));
          setRecordLoading(false);
        }
      });

    return () => controller.abort();
  }, [selectedId]);

  function applyFilters(
    event: FormEvent<HTMLFormElement>,
  ) {
    event.preventDefault();

    setOffset(0);

    setFilters({
      ...draftFilters,
      search: draftFilters.search.trim(),
      tag: draftFilters.tag.trim(),
    });

    setRevision((value) => value + 1);
  }

  function clearFilters() {
    setDraftFilters({ ...INITIAL_FILTERS });
    setFilters({ ...INITIAL_FILTERS });
    setOffset(0);
    setRevision((value) => value + 1);
  }

  function filterByType(type: RecordType) {
    const updated: HistoryFilters = {
      ...INITIAL_FILTERS,
      type,
    };

    setDraftFilters(updated);
    setFilters(updated);
    setOffset(0);
  }

  function selectRecord(id: string) {
    if (actionBusy || selectedId === id) return;

    setSelectedId(id);
    setRecord(null);
    setRecordLoading(true);
    setRecordError("");
    setViewMode("report");
    setActionMessage("");
    setActionError("");
    setDeleteOpen(false);
    setDeleteConfirmed(false);
  }

  function closeRecord() {
    if (actionBusy) return;

    setSelectedId(null);
    setRecord(null);
    setRecordLoading(false);
    setRecordError("");
    setActionError("");
    setActionMessage("");
    setDeleteOpen(false);
    setDeleteConfirmed(false);
  }

  async function exportRecord() {
    if (!record || actionBusy) return;

    const recordId = record.record_id;

    setExporting(true);
    setActionError("");
    setActionMessage("");

    try {
      const result = await request<
        Record<string, unknown>
      >("/memory/export", "POST", {
        record_id: recordId,
        file_format: exportFormat,
        confirmed: true,
      });

      const filename =
        typeof result.filename === "string"
          ? result.filename
          : null;

      setActionMessage(
        filename
          ? `Export created on the backend: ${filename}`
          : `Export completed: ${JSON.stringify(result)}`,
      );
    } catch (error) {
      setActionError(getErrorMessage(error));
    } finally {
      setExporting(false);
    }
  }

  async function deleteRecord() {
    if (
      !record ||
      !deleteOpen ||
      !deleteConfirmed ||
      actionBusy
    ) {
      return;
    }

    const recordId = record.record_id;

    setDeleting(true);
    setActionError("");
    setActionMessage("");

    try {
      await request(
        `/memory/records/${recordId}`,
        "DELETE",
        {
          confirmed: true,
        },
      );

      setRecord(null);
      setSelectedId(null);
      setDeleteOpen(false);
      setDeleteConfirmed(false);

      setOffset(0);

      setRevision((value) => value + 1);

      setActionMessage(
        "Research record permanently deleted.",
      );
    } catch (error) {
      setActionError(getErrorMessage(error));
    } finally {
      setDeleting(false);
    }
  }

  const currentPage = Math.floor(offset / PAGE_SIZE) + 1;

  const totalPages = Math.max(
    1,
    Math.ceil(
      (history?.total_matches ?? 0) / PAGE_SIZE,
    ),
  );

  return (
    <div className="ra-workspace">
      <header className="ra-header">
        <div>
          <div className="ra-eyebrow">
            <Archive size={15} />
            PERSISTENT RESEARCH MEMORY
          </div>

          <h1>Research Archive</h1>

          <p>
            Manage, inspect and preserve research
            generated across the ATLAS intelligence
            platform.
          </p>
        </div>

        <button
          type="button"
          className="ra-button"
          disabled={loading || actionBusy}
          onClick={() =>
            setRevision((value) => value + 1)
          }
        >
          <RefreshCw
            size={15}
            className={loading ? "ra-spinner" : ""}
          />
          Refresh archive
        </button>
      </header>

      <div className="ra-storage-banner">
        <div className="ra-banner-icon">
          <Database size={23} />
        </div>

        <div>
          <strong>Local research memory</strong>

          <p>
            Persistent SQLite storage with structured
            research records and source metadata.
          </p>
        </div>

        <span className="ra-storage-label">
          LOCAL STORAGE
        </span>
      </div>

      {statsError && (
        <div className="ra-error" role="alert">
          <AlertTriangle size={18} />
          {statsError}
        </div>
      )}

      <div className="ra-stats-grid">
        <div className="ra-stat">
          <Archive size={19} />
          <span>Total saved records</span>
          <strong>{stats?.total_records ?? "—"}</strong>
        </div>

        <div className="ra-stat">
          <HardDrive size={19} />
          <span>Database size</span>

          <strong>
            {stats
              ? formatBytes(stats.database_size_bytes)
              : "—"}
          </strong>
        </div>

        <div className="ra-stat">
          <Database size={19} />
          <span>Schema version</span>
          <strong>{stats?.schema_version ?? "—"}</strong>
        </div>

        <div className="ra-stat">
          <Clock size={19} />
          <span>Latest record</span>

          <strong className="ra-stat-date">
            {formatDate(
              stats?.newest_record_at ?? null,
            )}
          </strong>
        </div>
      </div>

      <section className="ra-panel ra-distribution">
        <div className="ra-panel-heading">
          <div>
            <h2>Research distribution</h2>
            <p>Saved records grouped by capability.</p>
          </div>

          <span className="ra-muted">
            {stats?.total_records ?? "—"} records
          </span>
        </div>

        <div className="ra-distribution-grid">
          {RECORD_TYPES.map((type) => {
            const config = RECORD_CONFIG[type];

            const TypeIcon = config.Icon;

            const count = stats?.records_by_type[type] ?? 0;

            const percentage =
              stats && stats.total_records > 0
                ? (count / stats.total_records) * 100
                : 0;

            return (
              <button
                key={type}
                type="button"
                disabled={!stats || actionBusy}
                className={`ra-distribution-card ra-${config.color}`}
                onClick={() => filterByType(type)}
              >
                <div>
                  <TypeIcon size={18} />
                  <strong>{stats ? count : "—"}</strong>
                </div>

                <span>{config.label}</span>

                <div className="ra-chart-track">
                  <div
                    className="ra-chart-fill"
                    style={{
                      width: `${percentage}%`,
                    }}
                  />
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {actionMessage && !record && (
        <div className="ra-success" role="status">
          <CheckCircle2 size={18} />
          {actionMessage}
        </div>
      )}

      <div className="ra-main-grid">
        <section className="ra-panel ra-library">
          <div className="ra-panel-heading">
            <div>
              <h2>Research library</h2>

              <p>
                Search and browse stored research.
              </p>
            </div>

            <FolderOpen size={20} />
          </div>

          <form
            className="ra-filter-form"
            onSubmit={applyFilters}
          >
            <label className="ra-search-field">
              <Search size={17} />

              <input
                aria-label="Search research"
                placeholder="Search title or research query..."
                maxLength={500}
                value={draftFilters.search}
                onChange={(event) =>
                  setDraftFilters((previous) => ({
                    ...previous,
                    search: event.target.value,
                  }))
                }
              />
            </label>

            <div className="ra-filter-grid">
              <label>
                Record type

                <select
                  value={draftFilters.type}
                  onChange={(event) =>
                    setDraftFilters((previous) => ({
                      ...previous,

                      type: event.target.value as
                        | RecordType
                        | "all",
                    }))
                  }
                >
                  <option value="all">
                    All record types
                  </option>

                  {RECORD_TYPES.map((type) => (
                    <option key={type} value={type}>
                      {RECORD_CONFIG[type].label}
                    </option>
                  ))}
                </select>
              </label>

              <label>
                Sort order

                <select
                  value={draftFilters.sort}
                  onChange={(event) =>
                    setDraftFilters((previous) => ({
                      ...previous,

                      sort: event.target.value as SortOrder,
                    }))
                  }
                >
                  <option value="newest">
                    Newest first
                  </option>

                  <option value="oldest">
                    Oldest first
                  </option>
                </select>
              </label>

              <label className="ra-tag-filter">
                Research tag

                <input
                  placeholder="e.g. evidence"
                  maxLength={50}
                  value={draftFilters.tag}
                  onChange={(event) =>
                    setDraftFilters((previous) => ({
                      ...previous,
                      tag: event.target.value,
                    }))
                  }
                />
              </label>
            </div>

            <div className="ra-filter-actions">
              <button
                type="submit"
                className="ra-button ra-primary"
                disabled={loading || actionBusy}
              >
                <Search size={15} />
                Apply filters
              </button>

              <button
                type="button"
                className="ra-button"
                disabled={loading || actionBusy}
                onClick={clearFilters}
              >
                Clear
              </button>
            </div>
          </form>

          <div className="ra-results-meta">
            <span>
              {loading
                ? "Loading research..."
                : `${history?.total_matches ?? 0} matching records`}
            </span>

            {!loading && history && (
              <span>
                {(
                  history.duration_seconds * 1000
                ).toFixed(1)} ms
              </span>
            )}
          </div>

          {loading ? (
            <div className="ra-empty ra-small-empty">
              <Loader2
                size={28}
                className="ra-spinner"
              />
              <p>Loading research records...</p>
            </div>
          ) : historyError ? (
            <div className="ra-error" role="alert">
              <AlertTriangle size={18} />
              {historyError}
            </div>
          ) : !history || history.records.length === 0 ? (
            <div className="ra-empty ra-small-empty">
              <Archive size={32} />

              <h3>No research records found</h3>

              <p>
                Save research or change the current
                search filters.
              </p>
            </div>
          ) : (
            <div className="ra-record-list">
              {history.records.map((item) => {
                const config =
                  RECORD_CONFIG[item.record_type];

                const TypeIcon = config.Icon;

                return (
                  <button
                    key={item.record_id}
                    type="button"
                    disabled={actionBusy}
                    className={`ra-record-card ${
                      selectedId === item.record_id
                        ? "ra-selected"
                        : ""
                    }`}
                    onClick={() =>
                      selectRecord(item.record_id)
                    }
                  >
                    <div
                      className={`ra-record-icon ra-${config.color}`}
                    >
                      <TypeIcon size={19} />
                    </div>

                    <div className="ra-record-body">
                      <span
                        className={`ra-type-label ra-${config.color}`}
                      >
                        {config.label}
                      </span>

                      <h3>{item.title}</h3>

                      <p>{item.query}</p>

                      {item.tags.length > 0 && (
                        <div className="ra-tags">
                          {item.tags.map((tag) => (
                            <span key={tag}>
                              <Tag size={10} />
                              {tag}
                            </span>
                          ))}
                        </div>
                      )}

                      <div className="ra-record-meta">
                        <span>
                          {formatDate(item.created_at)}
                        </span>

                        <span>
                          {formatBytes(item.payload_bytes)}
                        </span>
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          )}

          <div className="ra-pagination">
            <button
              type="button"
              className="ra-button"
              disabled={
                loading ||
                offset === 0 ||
                actionBusy
              }
              onClick={() =>
                setOffset((value) =>
                  Math.max(0, value - PAGE_SIZE),
                )
              }
            >
              <ChevronLeft size={15} />
              Previous
            </button>

            <span>
              Page {currentPage} of {totalPages}
            </span>

            <button
              type="button"
              className="ra-button"
              disabled={
                loading ||
                !history?.has_more ||
                actionBusy
              }
              onClick={() =>
                setOffset((value) => value + PAGE_SIZE)
              }
            >
              Next
              <ChevronRight size={15} />
            </button>
          </div>
        </section>

        <section className="ra-panel ra-inspector">
          <div className="ra-panel-heading">
            <div>
              <h2>Research inspector</h2>

              <p>
                Restore and examine stored research.
              </p>
            </div>

            {selectedId && (
              <button
                type="button"
                aria-label="Close selected record"
                className="ra-icon-button"
                disabled={actionBusy}
                onClick={closeRecord}
              >
                <X size={18} />
              </button>
            )}
          </div>

          {recordLoading ? (
            <div className="ra-empty">
              <Loader2
                size={34}
                className="ra-spinner"
              />

              <h3>Restoring research record</h3>

              <p>Loading stored research data.</p>
            </div>
          ) : recordError ? (
            <div className="ra-error" role="alert">
              <AlertTriangle size={18} />
              {recordError}
            </div>
          ) : !record ? (
            <div className="ra-empty">
              <div className="ra-empty-icon">
                <BookOpen size={42} />
              </div>

              <h3>Select a research record</h3>

              <p>
                Choose an entry from the research
                library to view its complete report,
                metadata, export options and source
                information.
              </p>
            </div>
          ) : (
            <>
              <div className="ra-inspector-title">
                <span
                  className={`ra-type-label ra-${
                    RECORD_CONFIG[record.record_type].color
                  }`}
                >
                  {
                    RECORD_CONFIG[record.record_type]
                      .label
                  }
                </span>

                <h2>{record.title}</h2>

                <p>{record.query}</p>

                <span className="ra-verification">
                  <ShieldCheck size={14} />
                  Not independently verified
                </span>
              </div>

              <div className="ra-metadata-grid">
                <div>
                  <span>Model</span>

                  <strong>
                    {record.model_name ?? "Not applicable"}
                  </strong>
                </div>

                <div>
                  <span>Application version</span>

                  <strong>
                    v{record.application_version}
                  </strong>
                </div>

                <div>
                  <span>Created</span>

                  <strong>
                    {formatDate(record.created_at)}
                  </strong>
                </div>

                <div>
                  <span>Last updated</span>

                  <strong>
                    {formatDate(record.updated_at)}
                  </strong>
                </div>
              </div>

              <div className="ra-record-id">
                <span>RECORD IDENTIFIER</span>

                <code>{record.record_id}</code>
              </div>

              {record.tags.length > 0 && (
                <div className="ra-tags ra-inspector-tags">
                  {record.tags.map((tag) => (
                    <span key={tag}>
                      <Tag size={11} />
                      {tag}
                    </span>
                  ))}
                </div>
              )}

              <div className="ra-view-switch">
                <button
                  type="button"
                  className={
                    viewMode === "report"
                      ? "ra-view-active"
                      : ""
                  }
                  onClick={() => setViewMode("report")}
                >
                  <Eye size={15} />
                  Research report
                </button>

                <button
                  type="button"
                  className={
                    viewMode === "json"
                      ? "ra-view-active"
                      : ""
                  }
                  onClick={() => setViewMode("json")}
                >
                  <Code2 size={15} />
                  Raw JSON
                </button>
              </div>

              <div className="ra-report-content">
                {viewMode === "json" ? (
                  <pre className="ra-json">
                    {JSON.stringify(record, null, 2)}
                  </pre>
                ) : (
                  Object.entries(record.payload).map(
                    ([key, value]) => (
                      <details
                        key={key}
                        className="ra-report-section"
                        open={
                          value === null ||
                          typeof value !== "object"
                        }
                      >
                        <summary>
                          {humanize(key)}
                        </summary>

                        <div className="ra-report-value">
                          <PayloadValue value={value} />
                        </div>
                      </details>
                    ),
                  )
                )}
              </div>

              <section className="ra-action-section">
                <h3>
                  <Download size={17} />
                  Export research
                </h3>

                <p>
                  Create an export file in the local
                  backend research export directory.
                </p>

                <div className="ra-export-row">
                  <select
                    aria-label="Export file format"
                    disabled={actionBusy}
                    value={exportFormat}
                    onChange={(event) =>
                      setExportFormat(
                        event.target.value as ExportFormat,
                      )
                    }
                  >
                    <option value="json">
                      JSON document
                    </option>

                    <option value="markdown">
                      Markdown report
                    </option>
                  </select>

                  <button
                    type="button"
                    className="ra-button ra-primary"
                    disabled={actionBusy}
                    onClick={exportRecord}
                  >
                    {exporting ? (
                      <Loader2
                        size={15}
                        className="ra-spinner"
                      />
                    ) : (
                      <Download size={15} />
                    )}

                    {exporting ? "Exporting..." : "Export"}
                  </button>
                </div>

                <small className="ra-muted">
                  Exports are created on the local
                  backend. Browser downloads are not
                  currently enabled.
                </small>
              </section>

              <section className="ra-action-section ra-danger-zone">
                <h3>
                  <Trash2 size={17} />
                  Delete research record
                </h3>

                <p>
                  Permanently remove this research
                  record from the local archive.
                </p>

                {!deleteOpen ? (
                  <button
                    type="button"
                    className="ra-button ra-danger"
                    disabled={actionBusy}
                    onClick={() => {
                      setDeleteOpen(true);
                      setDeleteConfirmed(false);
                      setActionError("");
                      setActionMessage("");
                    }}
                  >
                    <Trash2 size={15} />
                    Delete record
                  </button>
                ) : (
                  <div className="ra-delete-confirmation">
                    <strong>
                      This action cannot be undone.
                    </strong>

                    <label>
                      <input
                        type="checkbox"
                        disabled={actionBusy}
                        checked={deleteConfirmed}
                        onChange={(event) =>
                          setDeleteConfirmed(
                            event.target.checked,
                          )
                        }
                      />

                      <span>
                        I confirm permanent deletion of
                        this research record.
                      </span>
                    </label>

                    <div className="ra-filter-actions">
                      <button
                        type="button"
                        className="ra-button ra-danger"
                        disabled={
                          !deleteConfirmed || actionBusy
                        }
                        onClick={deleteRecord}
                      >
                        {deleting
                          ? "Deleting..."
                          : "Confirm deletion"}
                      </button>

                      <button
                        type="button"
                        className="ra-button"
                        disabled={actionBusy}
                        onClick={() => {
                          setDeleteOpen(false);
                          setDeleteConfirmed(false);
                        }}
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                )}
              </section>

              {actionError && (
                <div className="ra-error" role="alert">
                  <AlertTriangle size={18} />
                  {actionError}
                </div>
              )}

              {actionMessage && (
                <div className="ra-success" role="status">
                  <CheckCircle2 size={18} />
                  {actionMessage}
                </div>
              )}
            </>
          )}
        </section>
      </div>

      <footer className="ra-footer">
        <Database size={14} />

        <span>
          ATLAS AI · Research Archive ·
          Persistent local research memory
        </span>
      </footer>
    </div>
  );
}
