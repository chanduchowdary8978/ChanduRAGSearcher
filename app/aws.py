
"""AWS S3 operations for ChanduRAGSearcher."""

import logging
from functools import lru_cache

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from app.config import Configsettings
from app.observability import trace


log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_s3_client():
    """Create and reuse an AWS S3 client."""

    session_kwargs = {}

    if Configsettings.aws_profile:
        session_kwargs["profile_name"] = Configsettings.aws_profile

    session = boto3.Session(**session_kwargs)

    return session.client(
        "s3",
        region_name=Configsettings.aws_region,
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "virtual"},
            connect_timeout=10,
            read_timeout=60,
            retries={
                "max_attempts": 3,
                "mode": "standard",
            },
        ),
    )


@trace("s3_upload")
def upload_file(file_path: str, s3_key: str) -> None:
    """Upload a local file to S3."""

    get_s3_client().upload_file(
        file_path,
        Configsettings.aws_s3_bucket,
        s3_key,
    )

    log.info("Uploaded S3 object: %s", s3_key)


@trace("s3_download")
def download_file(s3_key: str, destination: str) -> None:
    """Download an S3 object."""

    get_s3_client().download_file(
        Configsettings.aws_s3_bucket,
        s3_key,
        destination,
    )

    log.info("Downloaded S3 object: %s", s3_key)


@trace("s3_delete")
def delete_file(s3_key: str) -> None:
    """Delete an S3 object."""

    get_s3_client().delete_object(
        Bucket=Configsettings.aws_s3_bucket,
        Key=s3_key,
    )

    log.info("Deleted S3 object: %s", s3_key)


@trace("s3_object_exists")
def object_exists(s3_key: str) -> bool:
    """Check whether an S3 object exists."""

    try:
        get_s3_client().head_object(
            Bucket=Configsettings.aws_s3_bucket,
            Key=s3_key,
        )
        return True

    except ClientError as exc:
        error_code = exc.response.get("Error", {}).get("Code")
        status_code = exc.response.get(
            "ResponseMetadata", {}
        ).get("HTTPStatusCode")

        if error_code in ("404", "NoSuchKey", "NotFound"):
            return False

        if status_code == 404:
            return False

        raise


@trace("s3_get_object")
def get_object(s3_key: str):
    """Retrieve an S3 object response."""

    return get_s3_client().get_object(
        Bucket=Configsettings.aws_s3_bucket,
        Key=s3_key,
    )
