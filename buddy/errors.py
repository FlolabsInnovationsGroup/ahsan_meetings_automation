"""The error envelope and its HTTP mapping: the shared kit's, so that an error raised in the
console or in the chat is the same one the routes know."""

from __future__ import annotations

from .kit.errors import HTTP_STATUS, BuddyError, error_body

__all__ = ["HTTP_STATUS", "BuddyError", "error_body"]
