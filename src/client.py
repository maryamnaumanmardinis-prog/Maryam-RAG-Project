import weaviate
from config import WEAVIATE_URL, WEAVIATE_API_KEY, COHERE_API_KEY
import json


headers = {
    "X-Cohere-Api-Key": COHERE_API_KEY
}

# Python closes the connection when you leave the `with` block,
# even if an exception is raised inside it.
with weaviate.connect_to_weaviate_cloud(
    cluster_url=WEAVIATE_URL,  # Replace with your Weaviate Cloud URL
    auth_credentials=WEAVIATE_API_KEY,  # Replace with your Weaviate Cloud key
) as client:
    # Work with the client here - e.g.:
    assert client.is_ready()


