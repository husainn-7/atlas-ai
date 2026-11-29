
import { useState } from "react";
import type { FormEvent } from "react";

import {
  ShieldCheck,
  ShieldAlert,
  Search,
  Database,
  Globe,
  Layers,
  Brain,
  Clock,
  FileText,
  CheckCircle2,
  XCircle,
  AlertTriangle,
  CircleHelp,
  BookOpen,
  Quote,
  ExternalLink,
  Save,
  Loader2,
  RotateCcw,
  Activity,
  Info,
} from "lucide-react";

import "./EvidenceIntelligence.css";

type EvidenceMode = "local" | "academic" | "combined";

type ModelMode = "primary" | "light";

type AssessmentStatus =
  | "supported"
  | "partially_supported"
  | "contradicted"
  | "insufficient_evidence"
  | "unassessed";

interface EvidenceSource {
  source_id: string;
  origin: string;
  title: string;
  authors: string[];
  publication_year: number | null;
  url: string | null;
  doi: string | null;
  arxiv_id: string | null;
  document_id: string | null;
  filename: string | null;
  independently_verified: boolean;
}

interface EvidenceItem {
  evidence_id: string;
  source: EvidenceSource;
  content_type: string;
  text: string;
  page_number: number | null;
  chunk_id: string | null;
  start_character: number | null;
  end_character: number | null;
  relevance_score: number | null;
  retrieved_at: string;
}

interface EvidenceQuotation {
  evidence_id: string;
  relation: "supports" | "contradicts";
  quote: string;
}

interface ClaimAssessment {
  claim: string;
  status: AssessmentStatus;
  supporting_evidence_ids: string[];
  contradicting_evidence_ids: string[];
  explanation: string;
  limitations: string[];
  independently_verified: boolean;
  quotations: EvidenceQuotation[];
}

interface EvidenceReport {
  query: string;
  evidence: {
    query: string;
    items: EvidenceItem[];
    total_evidence: number;
    duration_seconds: number;
    warnings: string[];
    independently_verified: boolean;
  };
  assessments: ClaimAssessment[];
  duration_seconds: number;
  independently_verified: boolean;
}

interface SavedResearch {
  status: string;
  record_id: string;
  record_type: string;
}

const API = "/api/v1";

const STATUS_CONFIG = {
  supported: {
    label: "Supported",
    description:
      "Selected evidence provisionally supports the submitted claim.",
    tone: "positive",
    Icon: CheckCircle2,
  },
  partially_supported: {
    label: "Partially Supported",
    description:
      "The selected evidence contains conflicting support judgments.",
    tone: "warning",
    Icon: AlertTriangle,
  },
  contradicted: {
    label: "Contradicted",
    description:
      "The model classified selected evidence as conflicting with the claim.",
    tone: "negative",
    Icon: XCircle,
  },
  insufficient_evidence: {
    label: "Insufficient Evidence",
    description:
      "The available evidence does not establish adequate support or contradiction.",
    tone: "neutral",
    Icon: CircleHelp,
  },
  unassessed: {
    label: "Unassessed",
    description:
      "A valid evidence assessment could not be established.",
    tone: "neutral",
    Icon: ShieldAlert,
  },
};

const SOURCE_OPTIONS = [
  {
    value: "local" as const,
    label: "Local documents",
    description: "Search your indexed document library.",
    Icon: Database,
  },
  {
    value: "academic" as const,
    label: "Academic sources",
    description: "Retrieve academic research from external providers.",
    Icon: Globe,
  },
  {
    value: "combined" as const,
    label: "Combined evidence",
    description: "Search local documents and academic research.",
    Icon: Layers,
  },
];

const MODEL_NAMES: Record<ModelMode, string> = {
  primary: "llama3.2:latest",
  light: "llama3.2:1b",
};

function formatDuration(value: number): string {
  return `${value.toFixed(2)}s`;
}

function formatScore(value: number | null): string {
  if (value === null) {
    return "Not ranked";
  }

  return value.toFixed(4);
}

function formatOrigin(origin: string): string {
  const names: Record<string, string> = {
    local_document: "Local document",
    arxiv: "arXiv",
    crossref: "Crossref",
  };

  return names[origin] ?? origin;
}

function formatContentType(contentType: string): string {
  const names: Record<string, string> = {
    document_passage: "Document passage",
    abstract: "Academic abstract",
    bibliographic_metadata: "Bibliographic metadata",
  };

  return names[contentType] ?? contentType;
}

function safeExternalUrl(url: string | null): string | null {
  if (!url) return null;

  try {
    const parsed = new URL(url);

    return parsed.protocol === "https:" ? parsed.href : null;
  } catch {
    return null;
  }
}

async function postRequest<T>(
  path: string,
  payload: Record<string, unknown>,
): Promise<T> {
  const response = await fetch(`${API}${path}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
  });

  const data = await response.json();

  if (!response.ok) {
    const detail = data.detail;

    throw new Error(
      typeof detail === "string"
        ? detail
        : detail
          ? JSON.stringify(detail)
          : `Request failed with status ${response.status}.`,
    );
  }

  return data as T;
}

function EvidenceCard({
  item,
  assessment,
}: {
  item: EvidenceItem;
  assessment: ClaimAssessment;
}) {
  const supporting = assessment.supporting_evidence_ids.includes(
    item.evidence_id,
  );

  const contradicting =
    assessment.contradicting_evidence_ids.includes(item.evidence_id);

  const quotations = assessment.quotations.filter(
    (quotation) => quotation.evidence_id === item.evidence_id,
  );

  const externalUrl = safeExternalUrl(item.source.url);

  return (
    <article className="ei-evidence-card">
      <div className="ei-evidence-header">
        <div className="ei-source-icon">
          <FileText size={19} />
        </div>

        <div className="ei-source-heading">
          <h4>{item.source.title}</h4>

          <div className="ei-source-meta">
            <span>{formatOrigin(item.source.origin)}</span>

            {item.page_number !== null && (
              <span>Page {item.page_number}</span>
            )}

            {item.source.publication_year !== null && (
              <span>{item.source.publication_year}</span>
            )}
          </div>
        </div>

        <span
          className={`ei-tag ${
            supporting
              ? "ei-positive"
              : contradicting
                ? "ei-negative"
                : "ei-neutral"
          }`}
        >
          {supporting
            ? "Supports"
            : contradicting
              ? "Contradicts"
              : "Not cited"}
        </span>
      </div>

      {item.source.authors.length > 0 && (
        <p className="ei-authors">
          {item.source.authors.join(", ")}
        </p>
      )}

      <div className="ei-evidence-details">
        <span className="ei-tag ei-neutral">
          {formatContentType(item.content_type)}
        </span>

        <span className="ei-relevance">
          Relevance: {formatScore(item.relevance_score)}
        </span>
      </div>

      {item.relevance_score !== null && (
        <div className="ei-score-track">
          <div
            className="ei-score-fill"
            style={{
              width: `${Math.max(
                0,
                Math.min(1, item.relevance_score),
              ) * 100}%`,
            }}
          />
        </div>
      )}

      {quotations.map((quotation, index) => (
        <div
          key={`${quotation.evidence_id}-${index}`}
          className={`ei-quotation ${
            quotation.relation === "supports"
              ? "ei-quotation-positive"
              : "ei-quotation-negative"
          }`}
        >
          <div className="ei-quotation-label">
            <Quote size={14} />

            {quotation.relation === "supports"
              ? "Supporting quotation"
              : "Contradicting quotation"}
          </div>

          <p>{quotation.quote}</p>
        </div>
      ))}

      <details className="ei-details">
        <summary>View complete evidence excerpt</summary>

        <p className="ei-excerpt">{item.text}</p>

        <div className="ei-provenance">
          <span>Evidence ID: {item.evidence_id}</span>

          <span>Source ID: {item.source.source_id}</span>

          {item.start_character !== null &&
            item.end_character !== null && (
              <span>
                Character range: {item.start_character}–
                {item.end_character}
              </span>
            )}

          {item.source.doi && (
            <span>DOI: {item.source.doi}</span>
          )}

          <span>Retrieved: {item.retrieved_at}</span>
        </div>
      </details>

      {externalUrl && (
        <a
          className="ei-source-link"
          href={externalUrl}
          target="_blank"
          rel="noopener noreferrer"
        >
          Open original source
          <ExternalLink size={13} />
        </a>
      )}
    </article>
  );
}

type AssessmentMethod = "nli" | "llm";

const NLI_MODEL_NAME =
  "cross-encoder/nli-MiniLM2-L6-H768";

export default function EvidenceIntelligence() {
  const [claim, setClaim] = useState("");

  const [source, setSource] =
    useState<EvidenceMode>("local");

  const [model, setModel] =
    useState<ModelMode>("primary");

  const [assessmentMethod, setAssessmentMethod] =
    useState<AssessmentMethod>("nli");

  const [usedMethod, setUsedMethod] =
    useState<AssessmentMethod | null>(null);

  const [academicQuery, setAcademicQuery] = useState("");

  const [confirmed, setConfirmed] = useState(false);

  const [externalConfirmed, setExternalConfirmed] =
    useState(false);

  const [nliProfile, setNliProfile] =
    useState<"lightweight" | "scientific">("lightweight");

  const [busy, setBusy] = useState(false);

  const [error, setError] = useState("");

  const [report, setReport] =
    useState<EvidenceReport | null>(null);

  const [usedModel, setUsedModel] =
    useState<string | null>(null);

  const [requestDuration, setRequestDuration] =
    useState<number | null>(null);

  const [saving, setSaving] = useState(false);

  const [savedId, setSavedId] = useState("");

  const [saveError, setSaveError] = useState("");

  const [evidenceFilter, setEvidenceFilter] = useState<
    "all" | "supporting" | "contradicting" | "uncited"
  >("all");

  const needsExternalConsent = source !== "local";

  const validClaim =
    claim.trim().length >= 1 &&
    claim.trim().length <= 1000;

  const effectiveAcademicQuery =
    academicQuery.trim() || claim.trim();

  const validAcademicQuery =
    !needsExternalConsent ||
    (
      effectiveAcademicQuery.length >= 3 &&
      effectiveAcademicQuery.length <= 500
    );

  const canSubmit =
    validClaim &&
    validAcademicQuery &&
    confirmed &&
    (!needsExternalConsent || externalConfirmed) &&
    !busy &&
    !saving;

  const assessment = report?.assessments[0] ?? null;

  const statusConfig = assessment
    ? STATUS_CONFIG[assessment.status]
    : null;

  const StatusIcon = statusConfig?.Icon ?? ShieldCheck;

  const filteredEvidence =
    report?.evidence.items.filter((item) => {
      if (!assessment || evidenceFilter === "all") {
        return true;
      }

      const supporting =
        assessment.supporting_evidence_ids.includes(
          item.evidence_id,
        );

      const contradicting =
        assessment.contradicting_evidence_ids.includes(
          item.evidence_id,
        );

      if (evidenceFilter === "supporting") {
        return supporting;
      }

      if (evidenceFilter === "contradicting") {
        return contradicting;
      }

      return !supporting && !contradicting;
    }) ?? [];

  function invalidateConsent() {
    setConfirmed(false);
    setExternalConfirmed(false);
  }

  function resetWorkspace() {
    if (busy || saving) return;

    setClaim("");
    setSource("local");
    setModel("primary");
    setAssessmentMethod("nli");
    setNliProfile("lightweight");
    setAcademicQuery("");
    setConfirmed(false);
    setExternalConfirmed(false);
    setReport(null);
    setError("");
    setSavedId("");
    setSaveError("");
    setUsedModel(null);
    setUsedMethod(null);
    setRequestDuration(null);
    setEvidenceFilter("all");
  }

  async function assessClaim(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (!canSubmit) return;

    const startedAt = performance.now();

    setBusy(true);
    setError("");
    setReport(null);
    setSavedId("");
    setSaveError("");
    setUsedModel(null);
    setUsedMethod(null);
    setRequestDuration(null);
    setEvidenceFilter("all");

    const selectedModel = model;
    const selectedMethod = assessmentMethod;
    const selectedProfile = nliProfile;

    const selectedModelName =
      selectedMethod === "nli"
        ? (
            selectedProfile === "scientific"
              ? "hassanedwan/citecheck-nli-ft-base"
              : NLI_MODEL_NAME
          )
        : MODEL_NAMES[selectedModel];

    const payload: Record<string, unknown> = {
      claim: claim.trim(),
      source,
      model: selectedModel,
      assessment_method: selectedMethod,
      nli_profile: selectedMethod === "nli"
        ? selectedProfile
        : "lightweight",
      confirmed: true,
      external_confirmed:
        needsExternalConsent && externalConfirmed,
    };

    if (
      needsExternalConsent &&
      academicQuery.trim().length > 0
    ) {
      payload.academic_query = academicQuery.trim();
    }

    setConfirmed(false);
    setExternalConfirmed(false);

    try {
      const result = await postRequest<EvidenceReport>(
        "/evidence/assess",
        payload,
      );

      if (
        !Array.isArray(result.assessments) ||
        result.assessments.length === 0 ||
        !result.evidence ||
        !Array.isArray(result.evidence.items)
      ) {
        throw new Error(
          "The backend returned an invalid assessment report.",
        );
      }

      setReport(result);
      setUsedModel(selectedModelName);
      setUsedMethod(selectedMethod);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Evidence assessment failed.",
      );
    } finally {
      setRequestDuration(
        (performance.now() - startedAt) / 1000,
      );

      setBusy(false);
    }
  }

  async function saveAssessment() {
    if (
      !report ||
      !usedModel ||
      !usedMethod ||
      saving ||
      savedId
    ) {
      return;
    }

    setSaving(true);
    setSaveError("");

    try {
      const saved = await postRequest<SavedResearch>(
        "/memory/save",
        {
          record_type: "evidence_assessment",
          query: report.query,
          title: `Evidence: ${report.query.slice(0, 200)}`,
          payload: report,
          tags: [
            "evidence",
            "claim-assessment",
            usedMethod,
          ],
          model_name: usedModel,
          confirmed: true,
        },
      );

      if (!saved.record_id) {
        throw new Error(
          "The backend did not return a research record ID.",
        );
      }

      setSavedId(saved.record_id);
    } catch (requestError) {
      setSaveError(
        requestError instanceof Error
          ? requestError.message
          : "Unable to save assessment.",
      );
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="ei-workspace">
      <header className="ei-page-header">
        <div>
          <div className="ei-eyebrow">
            <ShieldCheck size={15} />
            RESEARCH VALIDATION
          </div>

          <h1>Evidence Intelligence</h1>

          <p>
            Investigate research claims against retrieved
            document passages and academic evidence.
          </p>
        </div>

        <button
          type="button"
          className="ei-secondary-button"
          onClick={resetWorkspace}
          disabled={busy || saving}
        >
          <RotateCcw size={15} />
          Reset workspace
        </button>
      </header>

      <div className="ei-capability-banner">
        <div className="ei-banner-icon">
          <ShieldCheck size={21} />
        </div>

        <div>
          <strong>Evidence assessment engine</strong>

          <p>
            Semantic retrieval, structured claim assessment,
            exact quotations and source traceability.
          </p>
        </div>

        <span className="ei-engine-label">
          <Activity size={14} />
          LOCAL INFERENCE
        </span>
      </div>

      <div className="ei-main-grid">
        <aside className="ei-config-panel ei-panel">
          <div className="ei-panel-heading">
            <div className="ei-heading-icon">
              <Search size={18} />
            </div>

            <div>
              <h2>Claim configuration</h2>
              <p>Define the assessment parameters.</p>
            </div>
          </div>

          <form
            className="ei-form"
            onSubmit={assessClaim}
          >
            <div className="ei-field">
              <label htmlFor="ei-claim">
                Research claim
              </label>

              <textarea
                id="ei-claim"
                value={claim}
                maxLength={1000}
                disabled={busy || saving}
                placeholder="Enter a specific claim that can be assessed against textual evidence..."
                onChange={(event) => {
                  setClaim(event.target.value);
                  invalidateConsent();
                }}
              />

              <div className="ei-field-footer">
                <span>Use a clear, testable statement.</span>
                <span>{claim.length}/1000</span>
              </div>
            </div>

            <fieldset
              className="ei-fieldset"
              disabled={busy || saving}
            >
              <legend>Evidence source</legend>

              <div className="ei-source-options">
                {SOURCE_OPTIONS.map((option) => {
                  const OptionIcon = option.Icon;

                  return (
                    <label
                      key={option.value}
                      className={`ei-source-option ${
                        source === option.value
                          ? "ei-selected"
                          : ""
                      }`}
                    >
                      <input
                        type="radio"
                        name="ei-source"
                        value={option.value}
                        checked={source === option.value}
                        onChange={() => {
                          setSource(option.value);
                          invalidateConsent();
                        }}
                      />

                      <OptionIcon size={18} />

                      <span>
                        <strong>{option.label}</strong>
                        <small>{option.description}</small>
                      </span>
                    </label>
                  );
                })}
              </div>
            </fieldset>

            {needsExternalConsent && (
              <div className="ei-field">
                <label htmlFor="ei-academic-query">
                  Academic search query
                  <span className="ei-optional">
                    Optional
                  </span>
                </label>

                <input
                  id="ei-academic-query"
                  value={academicQuery}
                  maxLength={500}
                  disabled={busy || saving}
                  placeholder="Alternative research keywords"
                  onChange={(event) => {
                    setAcademicQuery(event.target.value);
                    invalidateConsent();
                  }}
                />

                <p className="ei-help">
                  Leave empty to use the claim as the
                  academic search query, subject to backend
                  query limits.
                </p>
              </div>
            )}

            <div className="ei-field">
              <label htmlFor="ei-assessment-method">
                <Brain size={16} />
                Assessment method
              </label>

              <select
                id="ei-assessment-method"
                value={assessmentMethod}
                disabled={busy || saving}
                onChange={(event) => {
                  setAssessmentMethod(
                    event.target.value as AssessmentMethod,
                  );
                  invalidateConsent();
                }}
              >
                <option value="nli">
                  Semantic NLI - Recommended
                </option>

                <option value="llm">
                  Generative LLM assessment
                </option>
              </select>

              {assessmentMethod === "nli" ? (
                <div className="ei-model-note">
                  <Info size={15} />

                  <span>
                    Dedicated local NLI inference on your CPU.
                    Uses confidence-based abstention without
                    automatic generative fallback.
                    The first request may require model loading.
                  </span>
                </div>
              ) : (
                <div className="ei-model-note">
                  <Info size={15} />

                  <span>
                    Uses a local generative language model.
                    Inference may take several minutes.
                  </span>
                </div>
              )}
            </div>

            {assessmentMethod === "llm" ? (
              <div className="ei-field">
                <label htmlFor="ei-model">
                  <Brain size={16} />
                  Assessment model
                </label>

                <select
                  id="ei-model"
                  value={model}
                  disabled={busy || saving}
                  onChange={(event) => {
                    setModel(
                      event.target.value as ModelMode,
                    );

                    invalidateConsent();
                  }}
                >
                  <option value="primary">
                    Primary — Llama 3.2 3B
                  </option>

                  <option value="light">
                    Lightweight — Llama 3.2 1B
                  </option>
                </select>

                {model === "primary" ? (
                  <div className="ei-model-note">
                    <Info size={15} />

                    <span>
                      Recommended after the initial model
                      comparison. Local inference may be slow.
                    </span>
                  </div>
                ) : (
                  <div className="ei-model-note ei-model-warning">
                    <AlertTriangle size={15} />

                    <span>
                      Faster model with observed logical
                      classification errors. Review its
                      judgments carefully.
                    </span>
                  </div>
                )}
              </div>
            ) : (
              <div className="ei-field">
                <label htmlFor="ei-nli-profile">
                  <Brain size={16} />
                  Semantic inference model
                </label>

                <select
                  id="ei-nli-profile"
                  value={nliProfile}
                  disabled={busy || saving}
                  onChange={(event) => {
                    setNliProfile(
                      event.target.value as
                        "lightweight" | "scientific",
                    );
                    invalidateConsent();
                  }}
                >
                  <option value="lightweight">
                    Lightweight - MiniLM2
                  </option>

                  <option value="scientific">
                    Scientific - CiteCheck
                  </option>
                </select>

                <div className="ei-model-note">
                  <Info size={15} />

                  <span>
                    {nliProfile === "scientific"
                      ? "Scientific-domain NLI. Higher memory requirements and improved SciFact development-set performance."
                      : "Lightweight general-purpose NLI. Faster inference but limited scientific classification reliability."}
                  </span>
                </div>

                <p className="ei-help">
                  Switching profiles may require unloading
                  and loading local model weights.
                  Neither profile independently verifies
                  factual truth.
                </p>

                <p className="ei-help">
                  Evidence exceeding 700 characters
                  may be skipped to preserve complete
                  quotations without silent truncation.
                </p>
              </div>
            )}

            <div className="ei-consent-section">
              <label className="ei-consent">
                <input
                  type="checkbox"
                  checked={confirmed}
                  disabled={busy || saving}
                  onChange={(event) =>
                    setConfirmed(event.target.checked)
                  }
                />

                <span>
                  I confirm execution of this evidence
                  assessment using the selected settings.
                </span>
              </label>

              {needsExternalConsent && (
                <label className="ei-consent">
                  <input
                    type="checkbox"
                    checked={externalConfirmed}
                    disabled={busy || saving}
                    onChange={(event) =>
                      setExternalConfirmed(
                        event.target.checked,
                      )
                    }
                  />

                  <span>
                    I authorise external academic searches
                    and transmission of the research query
                    to academic providers.
                  </span>
                </label>
              )}
            </div>

            <button
              type="submit"
              className="ei-primary-button"
              disabled={!canSubmit}
            >
              {busy ? (
                <Loader2
                  size={18}
                  className="ei-spinner"
                />
              ) : (
                <ShieldCheck size={18} />
              )}

              {busy
                ? "Assessing evidence..."
                : "Assess claim"}
            </button>

            <p className="ei-form-note">
              Assessments are model-generated and do not
              constitute independent factual verification.
            </p>
          </form>
        </aside>

        <main className="ei-results-column">
          {busy && (
            <section
              className="ei-panel ei-loading-panel"
              role="status"
            >
              <div className="ei-loading-orbit">
                <Loader2
                  className="ei-spinner"
                  size={34}
                />
              </div>

              <h2>Evidence assessment in progress</h2>

              <p>
                ATLAS is retrieving evidence and evaluating
                its relationship to your claim.
              </p>

              <div className="ei-indeterminate-track">
                <div />
              </div>

              <small>
                {assessmentMethod === "nli"
                  ? "Semantic inference is designed for fast local classification. Initial model loading and evidence retrieval may take longer."
                  : "Generative model inference can take several minutes."}
                {" Avoid navigating away while the request is running."}
              </small>
            </section>
          )}

          {error && (
            <section
              className="ei-error-panel"
              role="alert"
            >
              <AlertTriangle size={20} />

              <div>
                <h3>Assessment failed</h3>
                <p>{error}</p>

                <small>
                  Review the evidence source, document
                  index and backend availability before
                  retrying.
                </small>
              </div>
            </section>
          )}

          {!report && !busy && !error && (
            <section className="ei-panel ei-empty-panel">
              <div className="ei-empty-icon">
                <ShieldCheck size={43} />
              </div>

              <h2>Evidence assessment workspace</h2>

              <p>
                Submit a research claim to investigate
                supporting and contradicting evidence,
                inspect source quotations and understand
                assessment limitations.
              </p>

              <div className="ei-empty-features">
                <div>
                  <Search size={22} />
                  <strong>Retrieve</strong>
                  <span>Relevant evidence</span>
                </div>

                <div>
                  <Brain size={22} />
                  <strong>Assess</strong>
                  <span>Claim relationships</span>
                </div>

                <div>
                  <BookOpen size={22} />
                  <strong>Inspect</strong>
                  <span>Traceable quotations</span>
                </div>
              </div>
            </section>
          )}

          {report && assessment && statusConfig && (
            <>
              <section
                className={`ei-panel ei-result-summary ei-status-${statusConfig.tone}`}
              >
                <div className="ei-result-top">
                  <span className="ei-section-label">
                    CLAIM ASSESSMENT
                  </span>

                  <span className="ei-tag ei-neutral">
                    Not independently verified
                  </span>
                </div>

                <div className="ei-result-status">
                  <StatusIcon size={34} />

                  <div>
                    <h2>{statusConfig.label}</h2>
                    <p>{statusConfig.description}</p>
                  </div>
                </div>

                <div className="ei-claim-block">
                  <span>ASSESSED CLAIM</span>
                  <p>{assessment.claim}</p>
                </div>

                <div className="ei-explanation">
                  <h3>
                    {usedMethod === "nli"
                      ? "Semantic assessment summary"
                      : "Model explanation"}
                  </h3>
                  <p>{assessment.explanation}</p>
                </div>
              </section>

              <div className="ei-metrics-grid">
                <div className="ei-metric-card">
                  <Database size={18} />
                  <span>Evidence collected</span>
                  <strong>
                    {report.evidence.total_evidence}
                  </strong>
                </div>

                <div className="ei-metric-card">
                  <CheckCircle2
                    size={18}
                    className="ei-green-icon"
                  />

                  <span>Supporting</span>

                  <strong>
                    {
                      assessment
                        .supporting_evidence_ids.length
                    }
                  </strong>
                </div>

                <div className="ei-metric-card">
                  <XCircle
                    size={18}
                    className="ei-red-icon"
                  />

                  <span>Contradicting</span>

                  <strong>
                    {
                      assessment
                        .contradicting_evidence_ids.length
                    }
                  </strong>
                </div>

                <div className="ei-metric-card">
                  <Quote size={18} />

                  <span>Exact quotations</span>

                  <strong>
                    {assessment.quotations.length}
                  </strong>
                </div>
              </div>

              <section className="ei-panel ei-performance">
                <div className="ei-panel-heading">
                  <div className="ei-heading-icon">
                    <Clock size={18} />
                  </div>

                  <div>
                    <h2>Execution metrics</h2>
                    <p>
                      Measured backend and request duration.
                    </p>
                  </div>
                </div>

                <div className="ei-performance-grid">
                  <div>
                    <span>Evidence collection</span>

                    <strong>
                      {formatDuration(
                        report.evidence.duration_seconds,
                      )}
                    </strong>
                  </div>

                  <div>
                    <span>Claim assessment</span>

                    <strong>
                      {formatDuration(
                        report.duration_seconds,
                      )}
                    </strong>
                  </div>

                  <div>
                    <span>Total request</span>

                    <strong>
                      {requestDuration !== null
                        ? formatDuration(requestDuration)
                        : "—"}
                    </strong>
                  </div>

                  <div>
                    <span>
                      {usedMethod === "nli"
                        ? "Requested NLI model"
                        : "Generative model"}
                    </span>

                    <strong className="ei-model-value">
                      {usedModel ?? "Unknown"}
                    </strong>
                  </div>
                </div>
              </section>

              {report.evidence.warnings.length > 0 && (
                <section className="ei-panel ei-warnings">
                  <h3>
                    <AlertTriangle size={18} />
                    Collection warnings
                  </h3>

                  <ul>
                    {report.evidence.warnings.map(
                      (warning, index) => (
                        <li key={index}>{warning}</li>
                      ),
                    )}
                  </ul>
                </section>
              )}

              <section className="ei-panel ei-evidence-panel">
                <div className="ei-panel-heading">
                  <div className="ei-heading-icon">
                    <BookOpen size={18} />
                  </div>

                  <div>
                    <h2>Evidence inspector</h2>
                    <p>
                      Examine retrieved sources and
                      assigned relationships.
                    </p>
                  </div>
                </div>

                <div className="ei-filter-bar">
                  {(
                    [
                      ["all", "All evidence"],
                      ["supporting", "Supporting"],
                      ["contradicting", "Contradicting"],
                      ["uncited", "Not cited"],
                    ] as const
                  ).map(([value, label]) => (
                    <button
                      key={value}
                      type="button"
                      className={
                        evidenceFilter === value
                          ? "ei-filter-active"
                          : ""
                      }
                      onClick={() =>
                        setEvidenceFilter(value)
                      }
                    >
                      {label}
                    </button>
                  ))}
                </div>

                <div className="ei-evidence-list">
                  {filteredEvidence.length === 0 ? (
                    <div className="ei-no-evidence">
                      <FileText size={24} />
                      No evidence matches this filter.
                    </div>
                  ) : (
                    filteredEvidence.map((item) => (
                      <EvidenceCard
                        key={item.evidence_id}
                        item={item}
                        assessment={assessment}
                      />
                    ))
                  )}
                </div>
              </section>

              <section className="ei-panel ei-limitations">
                <div className="ei-panel-heading">
                  <div className="ei-heading-icon ei-warning-icon">
                    <ShieldAlert size={18} />
                  </div>

                  <div>
                    <h2>Assessment limitations</h2>

                    <p>
                      Review these constraints before
                      interpreting the results.
                    </p>
                  </div>
                </div>

                <ul>
                  {assessment.limitations.map(
                    (limitation, index) => (
                      <li key={index}>{limitation}</li>
                    ),
                  )}

                  <li>
                    Semantic relevance is not a probability
                    that a claim is true.
                  </li>

                  <li>
                    Exact quotations establish source
                    traceability, not independent verification.
                  </li>
                </ul>
              </section>

              <section className="ei-panel ei-save-panel">
                <div className="ei-panel-heading">
                  <div className="ei-heading-icon">
                    <Save size={18} />
                  </div>

                  <div>
                    <h2>Research Archive</h2>
                    <p>
                      Preserve the complete assessment
                      report in local research memory.
                    </p>
                  </div>
                </div>

                <button
                  type="button"
                  className="ei-primary-button"
                  onClick={saveAssessment}
                  disabled={saving || Boolean(savedId)}
                >
                  {saving ? (
                    <Loader2
                      size={17}
                      className="ei-spinner"
                    />
                  ) : savedId ? (
                    <CheckCircle2 size={17} />
                  ) : (
                    <Save size={17} />
                  )}

                  {saving
                    ? "Saving assessment..."
                    : savedId
                      ? "Assessment saved"
                      : "Save assessment"}
                </button>

                {savedId && (
                  <div className="ei-save-success">
                    <CheckCircle2 size={16} />

                    <div>
                      <strong>Research record saved</strong>
                      <small>{savedId}</small>
                    </div>
                  </div>
                )}

                {saveError && (
                  <p className="ei-inline-error">
                    {saveError}
                  </p>
                )}
              </section>
            </>
          )}
        </main>
      </div>

      <footer className="ei-footer">
        <ShieldCheck size={14} />

        <span>
          ATLAS AI · Evidence Intelligence ·
          Source-grounded assessment
        </span>
      </footer>
    </div>
  );
}
