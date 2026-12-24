import os

# Unit tests run without downloading an embedding model; dense retrieval is tested with a fake embedder.
os.environ.setdefault("MF_AGENT_RETRIEVAL", "keyword")
