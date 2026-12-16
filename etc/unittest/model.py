import unittest
import g4f
from g4f import ChatCompletion
from .mocks import ModelProviderMock

DEFAULT_MESSAGES = [{"role": "user", "content": "Hello"}]

test_model = g4f.models.Model(
    name="test/test_model", base_provider="", best_provider=ModelProviderMock
)


class TestPassModel(unittest.TestCase):
    def setUp(self):
        # Register per test, not only at import time:
        # ModelUtils.refresh() rebuilds ``convert`` from the registry
        # (e.g. after an unknown gemini-* lookup in test_registry),
        # which drops this entry. Without it, "test_model" resolves
        # to the default provider list and the test calls live
        # providers instead of the mock, depending on test order.
        self._saved = g4f.models.ModelUtils.convert.get("test_model")
        g4f.models.ModelUtils.convert["test_model"] = test_model

    def tearDown(self):
        if self._saved is None:
            g4f.models.ModelUtils.convert.pop("test_model", None)
        else:
            g4f.models.ModelUtils.convert["test_model"] = self._saved

    def test_model_instance(self):
        response = ChatCompletion.create(test_model, DEFAULT_MESSAGES)
        self.assertEqual(test_model.name, response)

    def test_model_name(self):
        response = ChatCompletion.create("test_model", DEFAULT_MESSAGES)
        self.assertEqual(test_model.name, response)

    def test_model_pass(self):
        response = ChatCompletion.create(
            "test/test_model", DEFAULT_MESSAGES, ModelProviderMock
        )
        self.assertEqual(test_model.name, response)
