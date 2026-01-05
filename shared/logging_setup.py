"""Simple logging setup for the shared module.

Provides a get_logger function compatible with the PEM sampler.
"""

import logging


def get_logger(name: str) -> logging.Logger:
    """Get a logger with the given name.

    Args:
        name: Logger name (typically __name__)

    Returns:
        logging.Logger instance
    """
    return logging.getLogger(name)
