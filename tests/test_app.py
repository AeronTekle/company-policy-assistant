"""Opens the website as a new visitor. Gemini is replaced, so no key or quota is used."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import policy_engine
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / 'app.py')


def fake_request(client, model, operation, body):
    if operation == 'batchEmbedContents':
        return {'embeddings': [{'values': [1, n]} for n in range(len(body['requests']))]}
    if operation == 'embedContent':
        return {'embedding': {'values': [1, 0]}}
    if operation == 'countTokens':
        return {'totalTokens': 8}
    reply = json.dumps({'answer': '15 days', 'policy_ids': []})
    return {'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'text': reply}]}}], 'usageMetadata': {}}


class NewVisitorTest(unittest.TestCase):
    def test_all_three_methods_answer_the_first_question(self):
        real = policy_engine.build_index
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(policy_engine.Gemini, 'request', fake_request), \
                patch.object(policy_engine, 'build_index', lambda client, records: real(client, records, directory)):
            app = AppTest.from_file(APP, default_timeout=60)
            app.secrets['GEMINI_API_KEY'] = 'test-key'
            app.run()
            next(b for b in app.button if b.label == 'Compare the three methods').click().run()
        self.assertFalse(app.exception)
        self.assertEqual([r['method'] for r in app.session_state['current']], ['rules', 'full_context', 'rag'])
        self.assertFalse([r['error'] for r in app.session_state['current'] if 'error' in r])


if __name__ == '__main__':
    unittest.main()
