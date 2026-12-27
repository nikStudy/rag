import os
import unittest
from unittest.mock import patch

from examples.provider_integrations import (
    groq_chat,
    groq_vision_chat,
    langsmith_tracing_enabled,
    tavily_search,
)


class ProviderIntegrationTests(unittest.TestCase):
    def test_missing_groq_key_is_explicit(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "GROQ_API_KEY"):
                groq_chat([{"role": "user", "content": "synthetic question"}])

    def test_missing_tavily_key_is_explicit(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "TAVILY_API_KEY"):
                tavily_search("synthetic query")

    def test_missing_vision_key_is_explicit(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "GROQ_API_KEY"):
                groq_vision_chat("describe", "https://example.com/synthetic.png")

    def test_langsmith_detection(self):
        with patch.dict(os.environ, {"LANGSMITH_API_KEY": "test"}, clear=True):
            self.assertTrue(langsmith_tracing_enabled())
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(langsmith_tracing_enabled())
