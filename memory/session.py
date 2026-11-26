
from memory.restoration import ResearchRecordCodec

from memory.repository import ResearchMemoryError

from memory.schemas import ResearchRecord


class ResearchSession:

    def __init__(self):
        self._latest_record = None

    @property
    def has_result(self):
        return self._latest_record is not None

    def remember(
        self,
        result,
        *,
        query,
        title=None,
        model_name=None,
    ):

        record = ResearchRecordCodec.encode(
            result,
            query=query,
            title=title,
            model_name=model_name,
        )

        self._latest_record = record

        return record.model_copy(deep=True)

    def get_latest(self):

        if self._latest_record is None:
            return None

        return self._latest_record.model_copy(
            deep=True
        )

    def prepare_record(self, *, title=None, tags=None):

        if self._latest_record is None:

            raise ResearchMemoryError(
                "No research result is available to save."
            )

        data = self._latest_record.model_dump(
            exclude={
                "record_id",
                "created_at",
                "updated_at",
            }
        )

        if title is not None:
            data["title"] = title

        if tags is not None:
            data["tags"] = tags

        return ResearchRecord.model_validate(data)

    def clear(self):
        self._latest_record = None


research_session = ResearchSession()
