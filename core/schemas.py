
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

from core.config import (
    MAX_RESEARCH_TASKS,
    MAX_RESEARCH_OBJECTIVE_LENGTH,
)


# =========================================
# BASE SCHEMA
# =========================================

class AtlasSchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )


# =========================================
# RESEARCH OBJECTIVE
# =========================================

class ResearchObjective(AtlasSchema):

    objective: str = Field(
        min_length=5,
        max_length=MAX_RESEARCH_OBJECTIVE_LENGTH,
    )

    depth: Literal[
        "quick",
        "standard",
        "deep",
    ] = "standard"


# =========================================
# RESEARCH TASK
# =========================================

class ResearchTask(AtlasSchema):

    task_id: int = Field(
        ge=1,
        le=MAX_RESEARCH_TASKS,
    )

    title: str = Field(
        min_length=3,
        max_length=150,
    )

    description: str = Field(
        min_length=5,
        max_length=500,
    )

    priority: Literal[
        "low",
        "medium",
        "high",
    ]

    expected_output: str = Field(
        min_length=5,
        max_length=300,
    )


# =========================================
# RESEARCH PLAN
# =========================================

class ResearchPlan(AtlasSchema):

    objective: str = Field(
        min_length=5,
        max_length=MAX_RESEARCH_OBJECTIVE_LENGTH,
    )

    summary: str = Field(
        min_length=5,
        max_length=500,
    )

    tasks: list[ResearchTask] = Field(
        min_length=1,
        max_length=MAX_RESEARCH_TASKS,
    )


# =========================================
# STRUCTURED RESEARCH FINDING
# =========================================

class ResearchFinding(AtlasSchema):

    claim: str = Field(
        min_length=5,
        max_length=1000,
    )

    explanation: str = Field(
        min_length=5,
        max_length=1500,
    )

    confidence: Literal[
        "low",
        "medium",
        "high",
    ]

    source_ids: list[str] = Field(
        default_factory=list,
        max_length=10,
    )

    limitations: list[str] = Field(
        default_factory=list,
        max_length=5,
    )


# =========================================
# AGENT EXECUTION METADATA
# =========================================

class AgentExecutionMetadata(AtlasSchema):

    agent_name: str

    model: str

    status: Literal[
        "success",
        "failed",
    ]

    duration_seconds: float = Field(ge=0)

    prompt_tokens: int = Field(
        default=0,
        ge=0,
    )

    completion_tokens: int = Field(
        default=0,
        ge=0,
    )

    attempts: int = Field(
        default=1,
        ge=1,
    )


# =========================================
# INITIAL STRUCTURED RESPONSE
# =========================================

class StructuredAnswer(AtlasSchema):

    topic: str = Field(
        min_length=3,
        max_length=150,
    )

    summary: str = Field(
        min_length=5,
        max_length=1000,
    )

    key_points: list[str] = Field(
        min_length=1,
        max_length=5,
    )

    limitations: list[str] = Field(
        default_factory=list,
        max_length=5,
    )




# =========================================
# RESEARCHER OUTPUT SCHEMA
# =========================================

class ResearchResult(AtlasSchema):

    task_id: int = Field(
        ge=1,
        le=MAX_RESEARCH_TASKS,
    )

    task_title: str = Field(
        min_length=3,
        max_length=150,
    )

    summary: str = Field(
        min_length=5,
        max_length=1000,
    )

    findings: list[ResearchFinding] = Field(
        min_length=1,
        max_length=3,
    )

    knowledge_gaps: list[str] = Field(
        default_factory=list,
        max_length=5,
    )

    evidence_status: Literal[
        "unverified",
        "partially_verified",
        "verified",
    ] = "unverified"




# =========================================
# ANALYTICAL INSIGHT SCHEMA
# =========================================

class AnalyticalInsight(AtlasSchema):

    insight: str = Field(
        min_length=5,
        max_length=500,
    )

    reasoning: str = Field(
        min_length=5,
        max_length=750,
    )

    supporting_task_ids: list[int] = Field(
        min_length=1,
        max_length=MAX_RESEARCH_TASKS,
    )

    confidence: Literal[
        "low",
        "medium",
        "high",
    ]

    limitations: list[str] = Field(
        default_factory=list,
        max_length=3,
    )


# =========================================
# RESEARCH INCONSISTENCY SCHEMA
# =========================================

class ResearchInconsistency(AtlasSchema):

    description: str = Field(
        min_length=5,
        max_length=500,
    )

    related_task_ids: list[int] = Field(
        min_length=1,
        max_length=MAX_RESEARCH_TASKS,
    )

    severity: Literal[
        "low",
        "medium",
        "high",
    ]

    suggested_resolution: str = Field(
        min_length=5,
        max_length=500,
    )


# =========================================
# ANALYST OUTPUT SCHEMA
# =========================================

class AnalysisResult(AtlasSchema):

    objective: str = Field(
        min_length=5,
        max_length=MAX_RESEARCH_OBJECTIVE_LENGTH,
    )

    summary: str = Field(
        min_length=5,
        max_length=1000,
    )

    insights: list[AnalyticalInsight] = Field(
        min_length=1,
        max_length=3,
    )

    patterns: list[str] = Field(
        default_factory=list,
        max_length=3,
    )

    inconsistencies: list[ResearchInconsistency] = Field(
        default_factory=list,
        max_length=3,
    )

    assumptions: list[str] = Field(
        default_factory=list,
        max_length=3,
    )

    knowledge_gaps: list[str] = Field(
        default_factory=list,
        max_length=5,
    )

    overall_confidence: Literal[
        "low",
        "medium",
        "high",
    ]

    evidence_status: Literal[
        "unverified",
        "partially_verified",
        "verified",
    ] = "unverified"




# =========================================
# CRITICAL ISSUE SCHEMA
# =========================================

class CriticalIssue(AtlasSchema):

    issue_id: int = Field(
        ge=1,
        le=5,
    )

    category: Literal[
        "unsupported_claim",
        "logical_fallacy",
        "methodological_weakness",
        "overconfidence",
        "missing_evidence",
        "bias",
        "inconsistency",
        "scope_limitation",
    ]

    description: str = Field(
        min_length=5,
        max_length=500,
    )

    affected_insight_ids: list[int] = Field(
        default_factory=list,
        max_length=3,
    )

    related_task_ids: list[int] = Field(
        default_factory=list,
        max_length=MAX_RESEARCH_TASKS,
    )

    severity: Literal[
        "low",
        "medium",
        "high",
        "critical",
    ]

    explanation: str = Field(
        min_length=5,
        max_length=750,
    )

    recommendation: str = Field(
        min_length=5,
        max_length=500,
    )


# =========================================
# RESEARCH QUALITY ASSESSMENT SCHEMA
# =========================================

class ResearchQualityAssessment(AtlasSchema):

    relevance: int = Field(
        ge=0,
        le=100,
    )

    logical_consistency: int = Field(
        ge=0,
        le=100,
    )

    evidence_quality: int = Field(
        ge=0,
        le=100,
    )

    completeness: int = Field(
        ge=0,
        le=100,
    )

    uncertainty_awareness: int = Field(
        ge=0,
        le=100,
    )


# =========================================
# CRITIC OUTPUT SCHEMA
# =========================================

class CritiqueResult(AtlasSchema):

    objective: str = Field(
        min_length=5,
        max_length=MAX_RESEARCH_OBJECTIVE_LENGTH,
    )

    summary: str = Field(
        min_length=5,
        max_length=1000,
    )

    strengths: list[str] = Field(
        default_factory=list,
        max_length=3,
    )

    issues: list[CriticalIssue] = Field(
        default_factory=list,
        max_length=5,
    )

    quality_assessment: ResearchQualityAssessment

    revision_required: bool

    revision_recommendations: list[str] = Field(
        default_factory=list,
        max_length=5,
    )

    overall_quality: Literal[
        "poor",
        "fair",
        "good",
        "excellent",
    ]

    evidence_status: Literal[
        "unverified",
        "partially_verified",
        "verified",
    ] = "unverified"



# =========================================
# INDIVIDUAL CLAIM VERIFICATION SCHEMA
# =========================================

class ClaimVerification(AtlasSchema):

    claim_id: int = Field(
        ge=1,
        le=3,
    )

    claim: str = Field(
        min_length=5,
        max_length=500,
    )

    related_task_ids: list[int] = Field(
        min_length=1,
        max_length=MAX_RESEARCH_TASKS,
    )

    verification_status: Literal[
        "unverified",
        "partially_verified",
        "verified",
        "contradicted",
    ] = "unverified"

    internal_support: Literal[
        "none",
        "weak",
        "moderate",
        "strong",
    ]

    evidence_available: bool = False

    source_ids: list[str] = Field(
        default_factory=list,
        max_length=10,
    )

    reasoning: str = Field(
        min_length=5,
        max_length=500,
    )

    required_evidence: list[str] = Field(
        min_length=1,
        max_length=3,
    )

    confidence: Literal[
        "low",
        "medium",
        "high",
    ]


# =========================================
# VERIFICATION STATISTICS SCHEMA
# =========================================

class VerificationStatistics(AtlasSchema):

    total_claims: int = Field(
        ge=1,
        le=3,
    )

    verified_claims: int = Field(
        ge=0,
        le=3,
    )

    partially_verified_claims: int = Field(
        ge=0,
        le=3,
    )

    unverified_claims: int = Field(
        ge=0,
        le=3,
    )

    contradicted_claims: int = Field(
        ge=0,
        le=3,
    )

    available_sources: int = Field(
        ge=0,
    )

    verification_rate: float = Field(
        ge=0,
        le=100,
    )


# =========================================
# VERIFIER OUTPUT SCHEMA
# =========================================

class VerificationResult(AtlasSchema):

    objective: str = Field(
        min_length=5,
        max_length=MAX_RESEARCH_OBJECTIVE_LENGTH,
    )

    summary: str = Field(
        min_length=5,
        max_length=1000,
    )

    claim_assessments: list[ClaimVerification] = Field(
        min_length=1,
        max_length=3,
    )

    statistics: VerificationStatistics

    unsupported_conclusions: list[str] = Field(
        default_factory=list,
        max_length=3,
    )

    evidence_gaps: list[str] = Field(
        default_factory=list,
        max_length=5,
    )

    verification_recommendations: list[str] = Field(
        default_factory=list,
        max_length=5,
    )

    overall_confidence: Literal[
        "low",
        "medium",
        "high",
    ]

    evidence_status: Literal[
        "unverified",
        "partially_verified",
        "verified",
    ] = "unverified"

    external_verification_required: bool = True



# =========================================
# RESEARCH REPORT FINDING SCHEMA
# =========================================

class ReportFinding(AtlasSchema):

    finding_id: int = Field(
        ge=1,
        le=3,
    )

    title: str = Field(
        min_length=3,
        max_length=150,
    )

    conclusion: str = Field(
        min_length=5,
        max_length=750,
    )

    related_task_ids: list[int] = Field(
        min_length=1,
        max_length=MAX_RESEARCH_TASKS,
    )

    related_claim_ids: list[int] = Field(
        min_length=1,
        max_length=3,
    )

    confidence: Literal[
        "low",
        "medium",
        "high",
    ]

    evidence_status: Literal[
        "unverified",
        "partially_verified",
        "verified",
    ] = "unverified"

    source_ids: list[str] = Field(
        default_factory=list,
        max_length=10,
    )

    limitations: list[str] = Field(
        default_factory=list,
        max_length=3,
    )


# =========================================
# RESEARCH RECOMMENDATION SCHEMA
# =========================================

class ResearchRecommendation(AtlasSchema):

    recommendation_id: int = Field(
        ge=1,
        le=5,
    )

    recommendation: str = Field(
        min_length=5,
        max_length=500,
    )

    rationale: str = Field(
        min_length=5,
        max_length=500,
    )

    priority: Literal[
        "low",
        "medium",
        "high",
    ]

    external_evidence_required: bool = True


# =========================================
# RESEARCH REPORT SCHEMA
# =========================================

class ResearchReport(AtlasSchema):

    title: str = Field(
        min_length=5,
        max_length=200,
    )

    objective: str = Field(
        min_length=5,
        max_length=MAX_RESEARCH_OBJECTIVE_LENGTH,
    )

    executive_summary: str = Field(
        min_length=5,
        max_length=1500,
    )

    methodology: str = Field(
        min_length=5,
        max_length=1000,
    )

    key_findings: list[ReportFinding] = Field(
        min_length=1,
        max_length=3,
    )

    analytical_summary: str = Field(
        min_length=5,
        max_length=1000,
    )

    critical_limitations: list[str] = Field(
        min_length=1,
        max_length=5,
    )

    knowledge_gaps: list[str] = Field(
        default_factory=list,
        max_length=5,
    )

    recommendations: list[ResearchRecommendation] = Field(
        min_length=1,
        max_length=5,
    )

    conclusion: str = Field(
        min_length=5,
        max_length=1000,
    )

    quality_assessment: ResearchQualityAssessment

    verification_statistics: VerificationStatistics

    overall_quality: Literal[
        "poor",
        "fair",
        "good",
        "excellent",
    ]

    overall_confidence: Literal[
        "low",
        "medium",
        "high",
    ]

    evidence_status: Literal[
        "unverified",
        "partially_verified",
        "verified",
    ] = "unverified"

    revision_required: bool

    external_verification_required: bool = True

    report_status: Literal[
        "preliminary",
        "partially_verified",
        "verified",
    ] = "preliminary"
