import io
import json
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from policy_engine import Gemini, PolicyError, TryAgainError, VectorIndex, answer, build_index, load_policies, rules_search


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.records = load_policies()

    def test_database(self):
        self.assertEqual(len(self.records), 98)
        self.assertEqual(len({p['id'] for p in self.records}), 98)

    def test_rules_preserve_exact_evidence_and_no_tokens(self):
        result = answer('How many vacation days do employees receive?', 'rules', self.records)
        self.assertEqual(result['policies'][0]['title'], 'Vacation Policy')
        self.assertIn('15 vacation days', result['answer'])
        self.assertEqual(result['llm_total_tokens'], 0)

    def test_rules_unknown_does_not_invent(self):
        result = answer('What is the pension contribution percentage?', 'rules', self.records)
        self.assertEqual(result['answer'], 'No matching policy found.')

    def test_vector_index_uses_cosine_and_validates_dimension(self):
        index = VectorIndex(self.records[:3], [[2, 0], [0, 5], [-1, 0]])
        self.assertEqual(index.search([0, 2], 1)[0]['policy'], self.records[1])
        with self.assertRaises(PolicyError):
            index.search([1, 2, 3])

    def test_full_context_and_invalid_citations(self):
        class Fake:
            model = 'test-model'
            def generate(inner, question, context):
                self.assertEqual(context, self.records)
                return {'answer': 'Example', 'policy_ids': ['P001', 'FAKE']}, {'promptTokenCount': 10, 'candidatesTokenCount': 4, 'totalTokenCount': 14}
        result = answer('Reviews?', 'full_context', self.records, Fake())
        self.assertEqual(result['invalid_policy_ids'], ['FAKE'])
        self.assertEqual(result['llm_total_tokens'], 14)
        self.assertEqual(result['review']['unsupported'], 'unreviewed')

    def test_rag_only_passes_retrieved_evidence(self):
        class Fake:
            model, embedding_model = 'test-model', 'test-embedding'
            def embed(inner, text, document=False):
                return [0, 1], None
            def generate(inner, question, context):
                self.assertEqual(context, [self.records[1]])
                return {'answer': 'Example', 'policy_ids': [self.records[1]['id']]}, {}
        index = VectorIndex(self.records[:2], [[1, 0], [0, 1]])
        result = answer('Example?', 'rag', self.records, Fake(), index, k=1)
        self.assertIsNone(result['query_embedding_tokens'])
        self.assertEqual(result['query_embedding_tokens_estimate'], 2)
        self.assertEqual(result['embedding_tokens_source'], 'not_reported')
        self.assertIsNone(result['llm_total_tokens'])

    def test_index_resume_avoids_repeat_api_calls(self):
        class Fake:
            embedding_model = 'test-embedding'
            calls = 0
            def embed(inner, text, document=False):
                inner.calls += 1
                return [1, inner.calls], None
        client = Fake()
        with tempfile.TemporaryDirectory() as directory:
            _, first_setup = build_index(client, self.records[:2], directory)
            _, setup = build_index(client, self.records[:2], directory)
        self.assertEqual(client.calls, 2)
        self.assertEqual(setup['new_embeddings'], 0)
        self.assertIsNone(setup['index_tokens'])
        self.assertGreater(setup['index_tokens_estimate'], 0)
        self.assertEqual(setup['index_tokens_estimate'], first_setup['index_tokens_estimate'])
        self.assertEqual(setup['index_tokens_source'], 'not_reported')

    def test_embedding_reported_count_stays_separate_from_estimates(self):
        client = Gemini('test-key')
        for usage, expected in [({'promptTokenCount': 7}, 7), ({'totalTokenCount': 9}, 9), ({}, None)]:
            with self.subTest(usage=usage), patch.object(client, 'request', return_value={'embedding': {'values': [1, 0]}, 'usageMetadata': usage}):
                _, count = client.embed('Example?')
                self.assertEqual(count, expected)

    def test_embedding_exact_input_count_fallback_and_failure(self):
        client = Gemini('test-key')
        embedding = {'embedding': {'values': [1, 0]}}
        with patch.object(client, 'request', side_effect=[embedding, {'totalTokens': 8}]) as request:
            vector, count = client.embed('How many vacation days do employees receive?')
            self.assertEqual(count, 8)
            self.assertEqual(client.last_embedding_count_source, 'api_count_tokens')
            self.assertEqual(request.call_args.args[1], 'countTokens')
        with patch.object(client, 'request', side_effect=[embedding, PolicyError('Counting unavailable')]):
            vector, count = client.embed('Example?')
            self.assertEqual(vector, [1, 0])
            self.assertIsNone(count)
            self.assertEqual(client.last_embedding_count_source, 'not_reported')
        with patch.object(client, 'request', return_value={**embedding, 'usageMetadata': {'promptTokenCount': 7}}) as request:
            _, count = client.embed('Example?')
            self.assertEqual(count, 7)
            self.assertEqual(request.call_count, 1)

    def test_api_response_parsing_preserves_usage(self):
        client = Gemini('test-key')
        fake = {'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'text': '{"answer":"15 days","policy_ids":["P095"]}'}]}}], 'usageMetadata': {'totalTokenCount': 20}}
        with patch.object(client, 'request', return_value=fake):
            parsed, usage = client.generate('Vacation?', self.records)
        self.assertEqual(parsed['answer'], '15 days')
        self.assertEqual(usage['totalTokenCount'], 20)

    def test_all_policies_are_encoded_in_one_request(self):
        client = Gemini('test-key')
        batch = {'embeddings': [{'values': [1, 0]}, {'values': [0, 1]}]}
        with tempfile.TemporaryDirectory() as directory, patch.object(client, 'request', side_effect=[batch, {'totalTokens': 90}]) as request:
            index, setup = build_index(client, self.records[:2], directory)
            build_index(client, self.records[:2], directory)  # The saved vectors are reused.
        self.assertEqual([call.args[1] for call in request.call_args_list], ['batchEmbedContents', 'countTokens'])
        self.assertEqual(index.search([0, 1], 1)[0]['policy'], self.records[1])
        self.assertEqual(setup['new_embeddings'], 2)
        self.assertEqual(setup['index_tokens'], 90)

    def test_policies_are_encoded_one_at_a_time_if_the_combined_request_is_refused(self):
        client = Gemini('test-key')
        with tempfile.TemporaryDirectory() as directory, patch.object(client, 'embed_policies', side_effect=PolicyError('Refused')), patch.object(client, 'embed', return_value=([1, 0], 45)) as embed:
            _, setup = build_index(client, self.records[:3], directory)
        self.assertEqual(embed.call_count, 3)
        self.assertEqual(setup['index_tokens'], 135)

    def test_waiting_time_when_google_cannot_answer(self):
        def error(code, quota):
            details = [{'violations': [{'quotaId': quota}]}, {'retryDelay': '12s'}]
            return HTTPError('url', code, 'Error', {}, io.BytesIO(json.dumps({'error': {'details': details}}).encode()))
        for code, quota, wait in [(429, 'RequestsPerMinute', 13), (429, 'RequestsPerDay', None), (503, '', 3)]:
            with self.subTest(code=code, quota=quota), patch('policy_engine.urlopen', side_effect=error(code, quota)):
                with self.assertRaises(TryAgainError) as caught:
                    Gemini('test-key').embed('Example?')
                self.assertEqual(caught.exception.wait, wait)
                self.assertNotIn('test-key', str(caught.exception))


if __name__ == '__main__':
    unittest.main()

