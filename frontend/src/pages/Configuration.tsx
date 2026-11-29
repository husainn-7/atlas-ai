
import { useEffect, useState, useCallback } from "react";

import {
  Settings,
  Brain,
  SlidersHorizontal,
  Network,
  Users,
  FileText,
  Search,
  Database,
  Globe,
  ShieldCheck,
  Server,
  Lock,
  RefreshCw,
  Code2,
  CheckCircle2,
  AlertTriangle,
  Info,
  Loader2,
  Cpu,
  Copy,
  ChevronRight,
  Terminal,
} from "lucide-react";

import "./Configuration.css";

type ConfigValue =
  | string
  | number
  | boolean
  | string[]
  | null;

type ConfigSection = Record<string, ConfigValue>;

type SectionId =
  | "application"
  | "models"
  | "generation"
  | "research"
  | "agents"
  | "documents"
  | "retrieval"
  | "memory"
  | "academic_search"
  | "privacy"
  | "backend";

type ConfigurationResponse = {
  configuration_mode: string;
  configuration_notes: string[];
} & Record<SectionId, ConfigSection>;

const API = "/api/v1";

const SECTIONS = [
  {
    id: "application",
    label: "Application",
    description: "Application identity and development settings.",
    source: "core/config.py",
    Icon: Settings,
  },
  {
    id: "models",
    label: "Language models",
    description: "Local inference provider and configured models.",
    source: "core/config.py",
    Icon: Brain,
  },
  {
    id: "generation",
    label: "Generation",
    description: "Default generation parameters and inference limits.",
    source: "core/config.py",
    Icon: SlidersHorizontal,
  },
  {
    id: "research",
    label: "Research",
    description: "Research objectives, execution budgets and workflow limits.",
    source: "core/config.py",
    Icon: Network,
  },
  {
    id: "agents",
    label: "Research agents",
    description: "Configured agents and execution strategy.",
    source: "core/config.py",
    Icon: Users,
  },
  {
    id: "documents",
    label: "Document processing",
    description: "Supported document formats and processing limits.",
    source: "core/config.py",
    Icon: FileText,
  },
  {
    id: "retrieval",
    label: "Semantic retrieval",
    description: "Embedding configuration and vector retrieval defaults.",
    source: "core/config.py",
    Icon: Search,
  },
  {
    id: "memory",
    label: "Research memory",
    description: "Persistent storage configuration and record limits.",
    source: "memory/config.py",
    Icon: Database,
  },
  {
    id: "academic_search",
    label: "Academic search",
    description: "External research providers and network settings.",
    source: "research/config.py",
    Icon: Globe,
  },
  {
    id: "privacy",
    label: "Privacy and security",
    description: "Configured consent, persistence and external access policies.",
    source: "Multiple configuration modules",
    Icon: ShieldCheck,
  },
  {
    id: "backend",
    label: "Backend API",
    description: "Configured API host, port and operational limits.",
    source: "core/config.py",
    Icon: Server,
  },
] as const;

const FIELD_LABELS: Record<string, string> = {
  base_url: "Ollama endpoint",
  primary_model: "Primary model",
  lightweight_model: "Lightweight model",
  max_output_tokens: "Maximum output tokens",
  context_window: "Context window",
  default_top_k: "Default retrieval top K",
  embedding_dimensions: "Embedding dimensions",
  max_record_bytes: "Maximum record size",
  max_response_bytes: "Maximum provider response size",
  configured_request_body_limit_bytes:
    "Configured request body limit",
  automatic_research_saving: "Automatic research saving",
  automatic_history_storage: "Automatic history storage",
  default_external_search: "External search by default",
  command_execution_allowed: "Command execution allowed",
  external_memory_sync_allowed: "External memory synchronisation",
  independent_factual_verification:
    "Independent factual verification",
  https_required: "HTTPS required",
  user_agent: "Academic provider user agent",
};

const FIELD_NOTES: Record<string, string> = {
  request_body_limit_enforced: "HTTP request bodies are validated before endpoint processing.",
  document_request_limit_bytes: "Maximum HTTP body size for raw document imports (20 MiB).",
  memory_request_limit_bytes: "Maximum HTTP body size for research archive saves (12 MiB). Stored research records remain subject to a separate 10 MiB limit.",
  development_mode:
    "Configured development flag; not a deployment security guarantee.",

  default_temperature:
    "Default value. Individual research operations may override it.",

  reasoning_temperature:
    "Configured temperature for reasoning-oriented generation.",

  creative_temperature:
    "Configured temperature for creative generation.",

  random_seed:
    "A configured seed does not guarantee identical model outputs.",

  max_output_tokens:
    "Default generation budget. Individual operations may use different budgets.",

  context_window:
    "Configured context window, expressed in tokens.",

  default_external_search:
    "Explicitly authorised academic searches remain available.",

  independent_factual_verification:
    "Model-generated research is not independently fact-checked.",

  configured_request_body_limit_bytes:
    "Default HTTP request-body limit enforced by security middleware. Document imports and research archive saves have separate limits.",

  configured_host:
    "Configured host; the actual listening address depends on the server launch command.",

  configured_port:
    "Configured port; the actual listening port depends on the server launch command.",

  source_citations_required:
    "Configured citation policy does not guarantee every generated statement is factually correct.",

  max_retries:
    "Configured retry limit. Behaviour may differ between individual operations.",
};

function humanize(key: string): string {
  const label = key.replace(/_/g, " ");

  return label.charAt(0).toUpperCase() + label.slice(1);
}

function fieldLabel(key: string): string {
  return FIELD_LABELS[key] ?? humanize(key);
}

function formatBytes(value: number): string {
  if (value < 1024) {
    return `${value} B`;
  }

  if (value < 1024 * 1024) {
    return `${(value / 1024).toFixed(1)} KiB`;
  }

  return `${(value / (1024 * 1024)).toFixed(1)} MiB`;
}

function formatValue(
  key: string,
  value: ConfigValue,
): string {
  if (value === null) return "Not available";

  if (typeof value === "boolean") {
    return value ? "True" : "False";
  }

  if (Array.isArray(value)) {
    return value.join(", ");
  }

  if (typeof value === "number") {
    if (key.endsWith("_bytes")) {
      return formatBytes(value);
    }

    if (key.endsWith("_seconds")) {
      return `${value} s`;
    }

    if (key.endsWith("_ms")) {
      return `${value} ms`;
    }

    if (key.endsWith("_mb")) {
      return `${value} MB`;
    }

    return value.toLocaleString("en-GB");
  }

  return value;
}

function isConfigValue(
  value: unknown,
): value is ConfigValue {
  return (
    value === null ||
    typeof value === "string" ||
    typeof value === "boolean" ||
    (
      typeof value === "number" &&
      Number.isFinite(value)
    ) ||
    (
      Array.isArray(value) &&
      value.every(
        (entry) => typeof entry === "string",
      )
    )
  );
}

function isConfigurationResponse(
  value: unknown,
): value is ConfigurationResponse {
  if (
    !value ||
    typeof value !== "object" ||
    Array.isArray(value)
  ) {
    return false;
  }

  const data = value as Record<string, unknown>;

  if (data.configuration_mode !== "read_only") {
    return false;
  }

  if (
    !Array.isArray(data.configuration_notes) ||
    !data.configuration_notes.every(
      (note) => typeof note === "string",
    )
  ) {
    return false;
  }

  return SECTIONS.every((section) => {
    const content = data[section.id];

    return (
      content !== null &&
      typeof content === "object" &&
      !Array.isArray(content) &&
      Object.values(content).every(isConfigValue)
    );
  });
}

function ConfigurationValue({
  name,
  value,
}: {
  name: string;
  value: ConfigValue;
}) {
  if (typeof value === "boolean") {
    return (
      <span
        className={`cf-boolean ${
          value
            ? "cf-boolean-true"
            : "cf-boolean-false"
        }`}
      >
        <span className="cf-boolean-dot" />
        {value ? "True" : "False"}
      </span>
    );
  }

  if (Array.isArray(value)) {
    return (
      <div className="cf-array">
        {value.length === 0 ? (
          <span className="cf-muted">
            No configured entries
          </span>
        ) : (
          value.map((item, index) => (
            <span
              className="cf-value-tag"
              key={`${item}-${index}`}
            >
              {item}
            </span>
          ))
        )}
      </div>
    );
  }

  return (
    <span className="cf-value-text">
      {formatValue(name, value)}
    </span>
  );
}

export default function Configuration() {
  const [configuration, setConfiguration] =
    useState<ConfigurationResponse | null>(null);

  const [activeSection, setActiveSection] =
    useState<SectionId>("application");

  const [search, setSearch] = useState("");

  const [loading, setLoading] = useState(true);

  const [error, setError] = useState("");

  const [lastUpdated, setLastUpdated] =
    useState<string | null>(null);

  const [rawView, setRawView] = useState(false);

  const [copyMessage, setCopyMessage] = useState("");

  const loadConfiguration = useCallback(
    async (signal?: AbortSignal) => {
      setLoading(true);
      setError("");

      const controller = new AbortController();

      const abortRequest = () => controller.abort();

      signal?.addEventListener(
        "abort",
        abortRequest,
        { once: true },
      );

      if (signal?.aborted) {
        controller.abort();
      }

      const timeout = window.setTimeout(
        () => controller.abort(),
        10000,
      );

      try {
        const response = await fetch(
          `${API}/system/configuration`,
          {
            method: "GET",
            cache: "no-store",
            signal: controller.signal,
          },
        );

        if (!response.ok) {
          throw new Error(
            `Configuration request failed (${response.status}).`,
          );
        }

        const data: unknown = await response.json();

        if (!isConfigurationResponse(data)) {
          throw new Error(
            "Invalid configuration response received.",
          );
        }

        if (!signal?.aborted) {
          setConfiguration(data);
          setLastUpdated(new Date().toISOString());
          setCopyMessage("");
        }
      } catch (requestError) {
        if (!signal?.aborted) {
          setError(
            controller.signal.aborted
              ? "Configuration request timed out."
              : requestError instanceof Error
                ? requestError.message
                : "Unable to retrieve configuration.",
          );
        }
      } finally {
        window.clearTimeout(timeout);

        signal?.removeEventListener(
          "abort",
          abortRequest,
        );

        if (!signal?.aborted) {
          setLoading(false);
        }
      }
    },
    [],
  );

  useEffect(() => {
    const controller = new AbortController();

    const task = window.setTimeout(() => {
      void loadConfiguration(controller.signal);
    }, 0);

    return () => {
      window.clearTimeout(task);
      controller.abort();
    };
  }, [loadConfiguration]);

  const searchTerm = search.trim().toLowerCase();

  const selectedSection = SECTIONS.find(
    (section) => section.id === activeSection,
  )!;

  const SelectedIcon = selectedSection.Icon;

  const settingCount = configuration
    ? SECTIONS.reduce(
        (count, section) =>
          count +
          Object.keys(
            configuration[section.id],
          ).length,
        0,
      )
    : 0;

  const searchResults = configuration
    ? SECTIONS.map((section) => {
        const entries = Object.entries(
          configuration[section.id],
        ).filter(([key, value]) => {
          const searchable = [
            section.label,
            key,
            fieldLabel(key),
            formatValue(key, value),
          ]
            .join(" ")
            .toLowerCase();

          return searchable.includes(searchTerm);
        });

        return {
          section,
          entries,
        };
      }).filter((result) => result.entries.length > 0)
    : [];

  async function copyConfiguration() {
    if (!configuration) return;

    try {
      await navigator.clipboard.writeText(
        JSON.stringify(configuration, null, 2),
      );

      setCopyMessage("Configuration copied.");
    } catch {
      setCopyMessage(
        "Clipboard unavailable. Select and copy the JSON manually.",
      );
    }
  }

  function renderSettings(
    entries: [string, ConfigValue][],
  ) {
    return (
      <div className="cf-settings-list">
        {entries.map(([key, value]) => (
          <div
            className="cf-setting-row"
            key={key}
          >
            <div className="cf-setting-label">
              <strong>{fieldLabel(key)}</strong>

              <code>{key}</code>

              {FIELD_NOTES[key] && (
                <p>{FIELD_NOTES[key]}</p>
              )}
            </div>

            <div className="cf-setting-value">
              <ConfigurationValue
                name={key}
                value={value}
              />
            </div>
          </div>
        ))}
      </div>
    );
  }

  return (
    <div className="cf-workspace">
      <header className="cf-header">
        <div>
          <div className="cf-eyebrow">
            <Settings size={15} />
            SYSTEM PREFERENCES
          </div>

          <h1>Configuration</h1>

          <p>
            Inspect application settings, local model
            parameters, operational limits and
            research policies.
          </p>
        </div>

        <button
          type="button"
          className="cf-button cf-primary"
          disabled={loading}
          onClick={() => {
            void loadConfiguration();
          }}
        >
          <RefreshCw
            size={16}
            className={
              loading ? "cf-spinner" : ""
            }
          />

          {loading
            ? "Refreshing..."
            : "Refresh settings"}
        </button>
      </header>

      <section className="cf-policy-banner">
        <div className="cf-banner-icon">
          <Lock size={24} />
        </div>

        <div>
          <strong>Read-only configuration</strong>

          <p>
            Settings are retrieved from the backend.
            Configuration changes require source-level
            modification and may require a restart.
          </p>
        </div>

        <span className="cf-readonly-label">
          <Lock size={12} />
          READ ONLY
        </span>
      </section>

      {error && (
        <div className="cf-error" role="alert">
          <AlertTriangle size={20} />

          <div>
            <strong>Configuration unavailable</strong>
            <p>{error}</p>

            {configuration && (
              <small>
                Previously retrieved settings are
                displayed and may be outdated.
              </small>
            )}
          </div>
        </div>
      )}

      <div className="cf-summary-grid">
        <div className="cf-summary-card">
          <Settings size={19} />

          <span>Configuration categories</span>

          <strong>
            {configuration
              ? SECTIONS.length
              : "—"}
          </strong>
        </div>

        <div className="cf-summary-card">
          <SlidersHorizontal size={19} />

          <span>Exposed settings</span>

          <strong>
            {configuration
              ? settingCount
              : "—"}
          </strong>
        </div>

        <div className="cf-summary-card">
          <Cpu size={19} />

          <span>Inference mode</span>

          <strong className="cf-summary-small">
            {configuration
              ? humanize(
                  String(
                    configuration.models.inference_mode,
                  ),
                )
              : "—"}
          </strong>
        </div>

        <div className="cf-summary-card">
          <Server size={19} />

          <span>Application version</span>

          <strong className="cf-summary-small">
            {configuration
              ? `v${configuration.application.version}`
              : "—"}
          </strong>
        </div>
      </div>

      {loading && !configuration ? (
        <section className="cf-panel cf-loading">
          <Loader2
            size={35}
            className="cf-spinner"
          />

          <h2>Loading backend configuration</h2>

          <p>
            Retrieving configured values from the API.
          </p>
        </section>
      ) : configuration ? (
        <>
          <section className="cf-toolbar">
            <label className="cf-search">
              <Search size={18} />

              <input
                aria-label="Search configuration settings"
                placeholder="Search settings, values or categories..."
                value={search}
                maxLength={200}
                onChange={(event) => {
                  setSearch(event.target.value);
                  setRawView(false);
                }}
              />
            </label>

            <button
              type="button"
              className={`cf-button ${
                rawView ? "cf-active-button" : ""
              }`}
              onClick={() => {
                setRawView((previous) => !previous);
                setSearch("");
                setCopyMessage("");
              }}
            >
              <Code2 size={16} />

              {rawView
                ? "Settings view"
                : "Raw JSON"}
            </button>
          </section>

          {rawView ? (
            <section className="cf-panel">
              <div className="cf-panel-heading">
                <div className="cf-heading-icon">
                  <Code2 size={20} />
                </div>

                <div className="cf-heading-text">
                  <h2>Raw configuration</h2>

                  <p>
                    Complete configuration API response.
                  </p>
                </div>

                <button
                  type="button"
                  className="cf-button"
                  onClick={copyConfiguration}
                >
                  <Copy size={14} />
                  Copy JSON
                </button>
              </div>

              {copyMessage && (
                <p
                  className="cf-copy-message"
                  role="status"
                >
                  {copyMessage}
                </p>
              )}

              <pre className="cf-json">
                {JSON.stringify(
                  configuration,
                  null,
                  2,
                )}
              </pre>
            </section>
          ) : (
            <div className="cf-main-grid">
              <aside className="cf-panel cf-navigation">
                <h2>Settings categories</h2>

                <p>
                  Select a configuration section.
                </p>

                <nav aria-label="Configuration categories">
                  {SECTIONS.map((section) => {
                    const SectionIcon = section.Icon;

                    const count = Object.keys(
                      configuration[section.id],
                    ).length;

                    return (
                      <button
                        key={section.id}
                        type="button"
                        className={`cf-nav-item ${
                          activeSection === section.id &&
                          !searchTerm
                            ? "cf-nav-active"
                            : ""
                        }`}
                        onClick={() => {
                          setActiveSection(section.id);
                          setSearch("");
                        }}
                      >
                        <SectionIcon size={17} />

                        <span>{section.label}</span>

                        <small>{count}</small>

                        <ChevronRight size={12} />
                      </button>
                    );
                  })}
                </nav>
              </aside>

              <div className="cf-content">
                {searchTerm ? (
                  <section className="cf-panel">
                    <div className="cf-panel-heading">
                      <div className="cf-heading-icon">
                        <Search size={20} />
                      </div>

                      <div className="cf-heading-text">
                        <h2>Search results</h2>

                        <p>
                          {searchResults.reduce(
                            (total, result) =>
                              total +
                              result.entries.length,
                            0,
                          )}{" "}
                          matching settings
                        </p>
                      </div>
                    </div>

                    {searchResults.length === 0 ? (
                      <div className="cf-empty">
                        No settings match your search.
                      </div>
                    ) : (
                      searchResults.map(
                        ({ section, entries }) => (
                          <div
                            className="cf-search-group"
                            key={section.id}
                          >
                            <h3>{section.label}</h3>

                            {renderSettings(entries)}
                          </div>
                        ),
                      )
                    )}
                  </section>
                ) : (
                  <section className="cf-panel">
                    <div className="cf-panel-heading">
                      <div className="cf-heading-icon">
                        <SelectedIcon size={21} />
                      </div>

                      <div className="cf-heading-text">
                        <h2>
                          {selectedSection.label}
                        </h2>

                        <p>
                          {selectedSection.description}
                        </p>
                      </div>

                      <Lock
                        size={16}
                        className="cf-muted"
                      />
                    </div>

                    <div className="cf-source">
                      <Terminal size={14} />

                      <span>Configuration source</span>

                      <code>
                        {selectedSection.source}
                      </code>
                    </div>

                    {renderSettings(
                      Object.entries(
                        configuration[activeSection],
                      ),
                    )}
                  </section>
                )}

                <section className="cf-panel cf-notes">
                  <div className="cf-panel-heading">
                    <div className="cf-heading-icon">
                      <Info size={19} />
                    </div>

                    <div className="cf-heading-text">
                      <h2>Configuration notes</h2>

                      <p>
                        Operational scope and limitations.
                      </p>
                    </div>
                  </div>

                  {configuration.configuration_notes.map(
                    (note, index) => (
                      <div
                        className="cf-note"
                        key={index}
                      >
                        <Info size={15} />
                        <span>{note}</span>
                      </div>
                    ),
                  )}
                </section>
              </div>
            </div>
          )}

          <section className="cf-sync-footer">
            <CheckCircle2 size={16} />

            <div>
              <strong>
                {error
                  ? "Previously retrieved configuration"
                  : "Backend configuration retrieved"}
              </strong>

              <span>
                {lastUpdated
                  ? new Date(
                      lastUpdated,
                    ).toLocaleString("en-GB")
                  : "Not available"}
              </span>
            </div>

            <code>
              GET /api/v1/system/configuration
            </code>
          </section>
        </>
      ) : (
        <section className="cf-panel cf-empty">
          Configuration could not be loaded.
          Check the backend and refresh the settings.
        </section>
      )}

      <footer className="cf-footer">
        <ShieldCheck size={15} />

        ATLAS AI · Configuration ·
        Backend-controlled settings
      </footer>
    </div>
  );
}
