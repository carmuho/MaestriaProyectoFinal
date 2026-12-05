"""Manejo centralizado de errores para la aplicación."""

import logging
from typing import Optional


class ErrorHandler:
    """Registra errores con su contexto y traza para facilitar el diagnóstico."""

    def __init__(self, logger: Optional[logging.Logger] = None) -> None:
        self.logger = logger or logging.getLogger(__name__)

    def handle(self, error: Exception, context: str) -> None:
        """Registra el error sin ocultarlo ni reemplazar su contexto original."""
        self.logger.error(
            "%s: %s",
            context,
            error,
            exc_info=(type(error), error, error.__traceback__),
        )
