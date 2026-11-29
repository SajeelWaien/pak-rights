import unittest
from unittest.mock import patch

from llama_index.embeddings.openai_like import OpenAILikeEmbedding

from app.config import TokenLimitedOpenAILikeEmbedding
from llama_index.core import Settings


class EmbeddingRequestLimitTest(unittest.TestCase):
    def test_embedding_batches_respect_token_limit_and_preserve_inputs(self):
        batches = []

        def fake_get_text_embeddings(model, texts):
            batches.append(list(texts))
            return [[float(len(text))] for text in texts]

        model = TokenLimitedOpenAILikeEmbedding(
            model_name="test-embedding-model",
            api_key="test",
            api_base="https://example.invalid/v1",
            embed_batch_size=10,
            max_request_tokens=30,
        )
        inputs = [
            "a short input",
            "word " * 50,
            "another short input",
        ]

        with patch.object(
            OpenAILikeEmbedding,
            "_get_text_embeddings",
            fake_get_text_embeddings,
        ):
            embeddings = model.get_text_embedding_batch(inputs)

        self.assertEqual(len(embeddings), len(inputs))
        self.assertTrue(batches)
        for batch in batches:
            self.assertLessEqual(len(batch), model.embed_batch_size)
            self.assertLessEqual(
                sum(len(Settings.tokenizer(text)) for text in batch),
                model.max_request_tokens,
            )


if __name__ == "__main__":
    unittest.main()
