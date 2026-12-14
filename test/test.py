
import os
import json
import uuid
import tempfile
from pathlib import Path

import boto3
from dotenv import load_dotenv
from openai import OpenAI
from botocore.exceptions import ClientError

load_dotenv()

# ============================================================
# CONFIGURATION
# ============================================================

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
NVIDIA_BASE_URL = os.getenv(
    "NVIDIA_BASE_URL",
    "https://integrate.api.nvidia.com/v1"
)
NVIDIA_MODEL = os.getenv("NVIDIA_CHAT_MODEL")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_CHAT_MODEL = os.getenv(
    "OPENAI_CHAT_MODEL", "gpt-4o-mini"
)
OPENAI_EMBED_MODEL = os.getenv(
    "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
)

AWS_REGION = os.getenv("AWS_REGION", "ap-southeast-2")
AWS_BUCKET = os.getenv("AWS_S3_BUCKET")
AWS_PREFIX = os.getenv(
    "AWS_S3_PREFIX", "chanduragsearcher/documents/"
)

# ============================================================
# CLIENTS
# ============================================================

nvidia_client = (
    OpenAI(
        api_key=NVIDIA_API_KEY,
        base_url=NVIDIA_BASE_URL,
        timeout=60
    )
    if NVIDIA_API_KEY else None
)

openai_client = (
    OpenAI(
        api_key=OPENAI_API_KEY,
        timeout=60
    )
    if OPENAI_API_KEY else None
)

s3_client = boto3.client(
    "s3",
    region_name=AWS_REGION
)

# ============================================================
# UTILITIES
# ============================================================

results = {}


def report(name, status, details=""):
    results[name] = status

    symbol = "PASS" if status == "SUCCESS" else "FAIL"

    print(f"\n[{symbol}] {name}")

    if details:
        print(details)


# ============================================================
# TEST 1: NVIDIA NEMOTRON - PRIMARY LLM
# ============================================================


def test_nvidia():
    try:
        if not nvidia_client or not NVIDIA_MODEL:
            raise ValueError("NVIDIA configuration missing")

        response = nvidia_client.chat.completions.create(
            model=NVIDIA_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": "Reply with exactly: NEMOTRON_OK"
                }
            ],
            max_tokens=1024,
            temperature=0.2,
            extra_body={
                "chat_template_kwargs": {
                    "enable_thinking": False
                }
            }
        )

        choice = response.choices[0]
        answer = choice.message.content

        print("Finish reason:", choice.finish_reason)
        print("Response:", repr(answer))
        print("Usage:", response.usage.model_dump())

        if not answer:
            raise ValueError(
                "Empty response. Finish reason: "
                + str(choice.finish_reason)
            )

        report("NVIDIA NEMOTRON", "SUCCESS", answer)

    except Exception as error:
        report(
            "NVIDIA NEMOTRON",
            "FAILED",
            f"{type(error).__name__}: {error}"
        )


# ============================================================
# TEST 2: OPENAI GPT-4o MINI - FALLBACK LLM
# ============================================================

def test_openai_chat():
    try:
        if not openai_client:
            raise ValueError("OPENAI_API_KEY missing")

        response = openai_client.chat.completions.create(
            model=OPENAI_CHAT_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Explain RAG in one sentence."
                    )
                }
            ],
            max_tokens=100,
            temperature=0.2
        )

        answer = response.choices[0].message.content

        if not answer:
            raise ValueError("Empty response from OpenAI")

        report(
            "OPENAI FALLBACK LLM",
            "SUCCESS",
            f"Model: {OPENAI_CHAT_MODEL}\nResponse: {answer}"
        )

    except Exception as error:
        report(
            "OPENAI FALLBACK LLM",
            "FAILED",
            f"{type(error).__name__}: {error}"
        )


# ============================================================
# TEST 3: OPENAI EMBEDDINGS
# ============================================================

def test_embeddings():
    try:
        if not openai_client:
            raise ValueError("OPENAI_API_KEY missing")

        response = openai_client.embeddings.create(
            model=OPENAI_EMBED_MODEL,
            input="ChanduRAGSearcher document embedding test"
        )

        vector = response.data[0].embedding

        if len(vector) != 1536:
            raise ValueError(
                f"Expected 1536 dimensions, got {len(vector)}"
            )

        report(
            "OPENAI EMBEDDINGS",
            "SUCCESS",
            (
                f"Model: {OPENAI_EMBED_MODEL}\n"
                f"Dimensions: {len(vector)}\n"
                f"First 5 values: {vector[:5]}"
            )
        )

    except Exception as error:
        report(
            "OPENAI EMBEDDINGS",
            "FAILED",
            f"{type(error).__name__}: {error}"
        )


# ============================================================
# TEST 4: AWS S3 DOCUMENT STORAGE
# ============================================================

def test_s3():
    test_key = (
        f"{AWS_PREFIX.rstrip('/')}/"
        f"_connection_tests/{uuid.uuid4().hex}.txt"
    )

    test_content = (
        b"ChanduRAGSearcher S3 integration test."
    )

    uploaded = False

    try:
        if not AWS_BUCKET:
            raise ValueError("AWS_S3_BUCKET missing")

        # Upload
        s3_client.put_object(
            Bucket=AWS_BUCKET,
            Key=test_key,
            Body=test_content,
            ContentType="text/plain"
        )
        uploaded = True

        # Download
        response = s3_client.get_object(
            Bucket=AWS_BUCKET,
            Key=test_key
        )

        downloaded = response["Body"].read()

        if downloaded != test_content:
            raise ValueError("Downloaded content mismatch")

        report(
            "AWS S3 STORAGE",
            "SUCCESS",
            (
                f"Bucket: {AWS_BUCKET}\n"
                f"Region: {AWS_REGION}\n"
                f"Upload: SUCCESS\n"
                f"Download: SUCCESS\n"
                f"Verification: SUCCESS"
            )
        )

    except Exception as error:
        report(
            "AWS S3 STORAGE",
            "FAILED",
            f"{type(error).__name__}: {error}"
        )

    finally:
        # Delete only the unique test object created above.
        if uploaded:
            try:
                s3_client.delete_object(
                    Bucket=AWS_BUCKET,
                    Key=test_key
                )
                print("S3 test object cleaned up.")

            except Exception as error:
                print(
                    "WARNING: Could not delete test object:",
                    error
                )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 65)
    print("       CHANDURAGSEARCHER - PROVIDER INTEGRATION TEST")
    print("=" * 65)

    test_nvidia()
    test_openai_chat()
    test_embeddings()
    test_s3()

    print("\n" + "=" * 65)
    print("                  FINAL TEST SUMMARY")
    print("=" * 65)

    for name, status in results.items():
        print(f"{name:<25} : {status}")

    successful = sum(
        status == "SUCCESS"
        for status in results.values()
    )

    print("-" * 65)
    print(f"Passed: {successful}/{len(results)}")
    print(f"Failed: {len(results) - successful}/{len(results)}")
    print("=" * 65)
