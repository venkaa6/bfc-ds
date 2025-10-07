"""S3 helper utilities."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import boto3

logger = logging.getLogger(__name__)


def upload_directory(local_dir: Path, s3_uri: str, *, session: Optional[boto3.Session] = None) -> None:
    """Upload all files within ``local_dir`` to the provided ``s3_uri``."""

    session = session or boto3.Session()
    s3 = session.resource("s3")

    bucket_name, _, key_prefix = s3_uri.replace("s3://", "").partition("/")
    bucket = s3.Bucket(bucket_name)

    for path in local_dir.rglob("*"):
        if path.is_dir():
            continue
        relative_key = Path(key_prefix) / path.relative_to(local_dir)
        logger.info("Uploading %s to s3://%s/%s", path, bucket_name, relative_key)
        bucket.upload_file(str(path), str(relative_key))
