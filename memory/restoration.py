
from pydantic import ValidationError

from core.config import APP_VERSION

from core.schemas import (
    StructuredAnswer,
    ResearchReport,
)

from research.schemas import ResearchSearchResponse

from retrieval.rag_schemas import GroundedAnswer

from evidence.schemas import EvidenceAssessmentReport

from memory.schemas import ResearchRecord

from memory.repository import (
    ResearchRepository,
    ResearchMemoryError,
)


RECORD_SCHEMAS = {
    "structured_answer": StructuredAnswer,
    "research_report": ResearchReport,
    "academic_search": ResearchSearchResponse,
    "grounded_answer": GroundedAnswer,
    "evidence_assessment": EvidenceAssessmentReport,
}


class RecordRestorationError(ResearchMemoryError):
    pass


class ResearchRecordCodec:

    @staticmethod
    def get_schema(record_type):

        schema = RECORD_SCHEMAS.get(
            record_type
        )

        if schema is None:

            raise RecordRestorationError(
                "Unsupported research record type."
            )

        return schema

    @classmethod
    def encode(
        cls,
        result,
        *,
        query,
        title=None,
        tags=None,
        model_name=None,
    ):

        record_type = next(
            (
                name
                for name, schema
                in RECORD_SCHEMAS.items()
                if type(result) is schema
            ),
            None,
        )

        if record_type is None:

            raise RecordRestorationError(
                "Unsupported research result object."
            )

        schema = cls.get_schema(record_type)

        try:

            validated = schema.model_validate(
                result.model_dump(),
                strict=True,
            )

            if title is None:

                title = (
                    getattr(validated, "title", None)
                    or getattr(validated, "topic", None)
                    or query
                )[:250]

            record = ResearchRecord(
                record_type=record_type,

                title=title,

                query=query,

                payload=validated.model_dump(
                    mode="json"
                ),

                tags=[] if tags is None else tags,

                model_name=(
                    model_name
                    or getattr(
                        validated,
                        "model_name",
                        None,
                    )
                ),

                application_version=APP_VERSION,

                independently_verified=False,
            )

            cls.decode(record)

            return record

        except (ValidationError, TypeError, ValueError) as exc:

            raise RecordRestorationError(
                "Unable to encode research result."
            ) from exc

    @classmethod
    def decode(cls, record):

        if not isinstance(record, ResearchRecord):

            raise RecordRestorationError(
                "Expected a stored research record."
            )

        schema = cls.get_schema(
            record.record_type
        )

        try:

            result = schema.model_validate(
                record.payload,
                strict=True,
            )

        except ValidationError as exc:

            raise RecordRestorationError(
                "Stored payload does not match "
                "its research schema."
            ) from exc

        if getattr(
            result,
            "independently_verified",
            False,
        ):

            raise RecordRestorationError(
                "Unexpected independent verification status."
            )

        original_query = getattr(
            result,
            "query",
            None,
        )

        if (
            original_query is not None
            and original_query != record.query
        ):

            raise RecordRestorationError(
                "Stored research query mismatch."
            )

        return result


class ResearchMemoryService:

    def __init__(self, repository=None):

        self.repository = (
            repository
            if repository is not None
            else ResearchRepository()
        )

        self.codec = ResearchRecordCodec()

    def save_result(
        self,
        result,
        *,
        query,
        title=None,
        tags=None,
        model_name=None,
        confirmed=False,
    ):

        if confirmed is not True:

            raise ResearchMemoryError(
                "Saving research requires "
                "explicit confirmation."
            )

        record = self.codec.encode(
            result,

            query=query,

            title=title,

            tags=tags,

            model_name=model_name,
        )

        return self.repository.save(
            record,
            confirmed=True,
        )

    def restore(self, record_id):

        record = self.repository.get(
            record_id
        )

        if record is None:

            return None

        return self.codec.decode(record)
