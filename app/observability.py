
"""Privacy-first Rius tracing for ChanduRAGSearcher."""

import logging
from functools import wraps

from app.config import Configsettings

log = logging.getLogger(__name__)


def initialize():
    """Initialize Rius once during application startup."""

    if not Configsettings.rius_api_key or Configsettings.rius_disabled:
        log.info("Rius observability disabled")
        return

    try:
        import rius

        rius.init(
            service_name=Configsettings.rius_service_name,
            capture_content=False,
        )

        log.info("Rius observability enabled")

    except Exception:
        log.exception(
            "Rius initialization failed; application will continue without telemetry"
        )


def trace(name):
    """Trace function execution without capturing inputs or outputs."""

    def decorate(fn):
        if not Configsettings.rius_api_key or Configsettings.rius_disabled:
            return fn

        try:
            import rius

            return rius.observe(
                name=name,
                capture_input=False,
                capture_output=False,
            )(fn)

        except Exception:
            log.exception("Rius tracing unavailable for %s", name)
            return fn

    return decorate
