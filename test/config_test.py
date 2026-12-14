
from app.config import Configsettings

print("Application:", Configsettings.app_name)
print("Environment:", Configsettings.app_env)

print("Primary LLM:", Configsettings.nvidia_chat_model)
print("Fallback LLM:", Configsettings.openai_chat_model)

print("Embedding:", Configsettings.openai_embedding_model)
print("Embedding dimensions:", Configsettings.embed_dim)

print("Vector database:", Configsettings.vector_db)
print("Qdrant collection:", Configsettings.qdrant_collection)

print("AWS Region:", Configsettings.aws_region)
print("S3 Bucket:", Configsettings.aws_s3_bucket)

print("Max upload:", Configsettings.max_upload_bytes)
print("HITL:", Configsettings.hitl_enabled)
print("Memory turns:", Configsettings.memory_turns)
