import weaviate
from src.config import WEAVIATE_URL, WEAVIATE_API_KEY, COHERE_API_KEY


def get_client() -> weaviate.WeaviateClient:
    """Initializes and returns the Weaviate client configured with Cohere headers."""
    headers = {
        "X-Cohere-Api-Key": COHERE_API_KEY
    }

    return weaviate.connect_to_weaviate_cloud(
        cluster_url=WEAVIATE_URL,
        auth_credentials=WEAVIATE_API_KEY,
        headers=headers,
    )


if __name__ == "__main__":
    client = get_client()
    try:
        assert client.is_ready()
        print("Connected successfully to Weaviate Cloud!")
    finally:
        client.close()


