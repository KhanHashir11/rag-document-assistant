import torch
from transformers import AutoTokenizer, AutoModel


class CustomEmbeddings:

    def __init__(self):

        model_name = "sentence-transformers/all-MiniLM-L6-v2"

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)

        self.model.eval()

    def embed_documents(self, texts):

        all_embeddings = []

        for i in range(0, len(texts), 16):

            batch = texts[i:i + 16]

            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt"
            )

            with torch.no_grad():

                outputs = self.model(**inputs)

                # Mean pooling
                token_embeddings = outputs.last_hidden_state

                mask = inputs["attention_mask"].unsqueeze(-1)

                summed = (token_embeddings * mask).sum(dim=1)

                counts = mask.sum(dim=1).clamp(min=1)

                embeddings = summed / counts

                # Normalize vectors
                embeddings = torch.nn.functional.normalize(
                    embeddings,
                    p=2,
                    dim=1
                )

            all_embeddings.extend(embeddings.tolist())

        return all_embeddings

    def embed_query(self, text):

        return self.embed_documents([text])[0]


def get_embedding_model():

    return CustomEmbeddings()