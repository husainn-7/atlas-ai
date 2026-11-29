
"""Thread-safe, memory-conscious NLI model management."""

import gc

from threading import RLock

from evidence.nli import (
    NLIEngine,
    NLIModelError,
)

from evidence.nli_config import (
    NLI_MODEL_NAME,
)

from evidence.nli_registry import (
    get_model_profile,
    NLIRegistryError,
)


class NLIModelManager:
    """Manage one active local NLI model at a time."""

    def __init__(self, engine_factory=None):

        self._engine_factory = (
            engine_factory
            if engine_factory is not None
            else NLIEngine
        )

        self._engine = None

        self._model_name = None

        self._lock = RLock()

        self._load_count = 0

        self._switch_count = 0

        self._unload_count = 0

    @property
    def active_model(self):

        with self._lock:

            return self._model_name

    @property
    def is_loaded(self):

        with self._lock:

            return (
                self._engine is not None
                and self._engine.is_loaded
            )

    def _release_current(self):

        if self._engine is None:

            return

        self._engine.unload_model()

        self._engine = None

        self._model_name = None

        self._unload_count += 1

        gc.collect()

    def _activate(self, model_name):

        try:

            profile = get_model_profile(
                model_name
            )

        except NLIRegistryError as exception:

            raise NLIModelError(
                "Requested NLI model is not approved."
            ) from exception

        if (
            self._engine is not None
            and self._model_name == profile.name
            and self._engine.is_loaded
        ):

            return self._engine

        switching = (
            self._model_name is not None
            and self._model_name != profile.name
        )

        self._release_current()

        candidate = None

        try:

            candidate = self._engine_factory(
                model_name=profile.name,
                batch_size=profile.recommended_batch_size,
            )

            candidate.load_model()

            if not candidate.is_loaded:

                raise NLIModelError(
                    "NLI model did not load successfully."
                )

            if candidate.labels != profile.labels:

                raise NLIModelError(
                    "NLI model label order does not "
                    "match its approved profile."
                )

        except Exception:

            if candidate is not None:

                candidate.unload_model()

            gc.collect()

            raise

        self._engine = candidate

        self._model_name = profile.name

        self._load_count += 1

        if switching:

            self._switch_count += 1

        return self._engine

    def classify(
        self,
        premise,
        hypothesis,
        *,
        model_name=NLI_MODEL_NAME,
    ):

        with self._lock:

            engine = self._activate(
                model_name
            )

            return engine.classify(
                premise=premise,
                hypothesis=hypothesis,
            )

    def predict(
        self,
        pairs,
        *,
        model_name=NLI_MODEL_NAME,
    ):

        with self._lock:

            engine = self._activate(
                model_name
            )

            return engine.predict(pairs)

    def unload(self):

        with self._lock:

            self._release_current()

    def status(self):

        with self._lock:

            return {
                "active_model": self._model_name,
                "loaded": self.is_loaded,
                "load_count": self._load_count,
                "switch_count": self._switch_count,
                "unload_count": self._unload_count,
                "maximum_managed_models": 1,
                "automatic_fallback": False,
                "automatic_download": False,
            }
