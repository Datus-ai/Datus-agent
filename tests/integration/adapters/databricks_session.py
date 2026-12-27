"""Open the native Databricks session used by the weekly comparison tests."""

import logging
import time

_RESOURCE_UNAVAILABLE = "BAD_REQUEST: Cannot create the resource, please try again later."


def connect_warehouse(sql, config):
    """Retry only session allocation. Cursor creation and all SQL stay outside this loop."""
    delays = iter((5, 15))
    while True:
        try:
            return sql.connect(
                server_hostname=config.host,
                http_path=config.resolved_http_path(),
                access_token=config.access_token.get_secret_value(),
                catalog=config.catalog,
                schema=config.schema_name,
            )
        except sql.exc.RequestError as exc:
            # Subclasses include UnsafeToRetryError and non-recoverable network failures.
            if type(exc) is not sql.exc.RequestError or _RESOURCE_UNAVAILABLE not in str(exc):
                raise
            delay = next(delays, None)
            if delay is None:
                raise
            logging.getLogger(__name__).warning("Databricks session allocation failed. Retrying in %ds.", delay)
            time.sleep(delay)
