"""
01b_download_sample_from_s3.py
------------------------------
Downloads a random sample of N telemetry JSON files from S3.
Uses concurrent downloads for speed.

Designed for large buckets where downloading everything is impractical.

Usage:
    python src/01b_download_sample_from_s3.py
"""

import os
import random
import boto3
from botocore.exceptions import ClientError
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
BUCKET_NAME = "iot-energy-telemetry-kartik"
S3_PREFIX = "telemetry/"
REGION = "us-east-2"
LOCAL_DOWNLOAD_DIR = Path(__file__).parent.parent / "data" / "raw_json"

SAMPLE_SIZE = 5000          # number of files to randomly sample
MAX_WORKERS = 20            # parallel download threads
RANDOM_SEED = 42            # for reproducibility
# -----------------------------------------------------------------------------


def list_all_keys(s3_client):
    """List every object key under the prefix (paginated)."""
    print(f"Listing all objects in s3://{BUCKET_NAME}/{S3_PREFIX}")
    print("(this takes 30-90 seconds for ~125k objects)")

    paginator = s3_client.get_paginator("list_objects_v2")
    all_keys = []
    page_count = 0

    for page in paginator.paginate(Bucket=BUCKET_NAME, Prefix=S3_PREFIX):
        page_count += 1
        if "Contents" not in page:
            continue
        for obj in page["Contents"]:
            key = obj["Key"]
            if key.endswith(".json"):
                all_keys.append(key)
        if page_count % 10 == 0:
            print(f"  Listed {len(all_keys):,} keys so far...")

    print(f"  Total keys found: {len(all_keys):,}")
    return all_keys


def download_one(s3_client, bucket, key, local_dir):
    """Downloads a single object. Returns (success, key)."""
    filename = os.path.basename(key)
    local_path = local_dir / filename

    # Skip if already downloaded
    if local_path.exists():
        return (True, key, "skipped")

    try:
        s3_client.download_file(bucket, key, str(local_path))
        return (True, key, "downloaded")
    except ClientError as e:
        return (False, key, str(e))


def main():
    LOCAL_DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    random.seed(RANDOM_SEED)

    # Single client configured for the correct region
    s3 = boto3.client("s3", region_name=REGION)

    # ---- Step 1: List all keys ----
    start = time.time()
    all_keys = list_all_keys(s3)
    list_time = time.time() - start
    print(f"  Listing took {list_time:.1f}s\n")

    if len(all_keys) == 0:
        print("ERROR: No JSON files found in bucket.")
        print("Check bucket name, prefix, and region.")
        return

    # ---- Step 2: Randomly sample ----
    n_sample = min(SAMPLE_SIZE, len(all_keys))
    sampled_keys = random.sample(all_keys, n_sample)
    print(f"Randomly sampled {n_sample:,} keys (seed={RANDOM_SEED})")
    print(f"Downloading to {LOCAL_DOWNLOAD_DIR}")
    print(f"Using {MAX_WORKERS} parallel workers\n")

    # ---- Step 3: Parallel download ----
    start = time.time()
    downloaded = 0
    skipped = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(download_one, s3, BUCKET_NAME, key, LOCAL_DOWNLOAD_DIR): key
            for key in sampled_keys
        }

        for i, future in enumerate(as_completed(futures), 1):
            success, key, status = future.result()
            if success:
                if status == "downloaded":
                    downloaded += 1
                else:
                    skipped += 1
            else:
                failed += 1

            # Progress update every 250 files
            if i % 250 == 0 or i == n_sample:
                elapsed = time.time() - start
                rate = i / elapsed if elapsed > 0 else 0
                eta = (n_sample - i) / rate if rate > 0 else 0
                print(f"  [{i:5d}/{n_sample}]  "
                      f"✓{downloaded}  ↷{skipped}  ✗{failed}  "
                      f"({rate:.0f}/s, ETA {eta:.0f}s)")

    elapsed = time.time() - start
    print("\n" + "=" * 60)
    print("DOWNLOAD COMPLETE")
    print("=" * 60)
    print(f"Downloaded:    {downloaded:,}")
    print(f"Already saved: {skipped:,}")
    print(f"Failed:        {failed:,}")
    print(f"Time elapsed:  {elapsed:.1f}s")
    print(f"Local files:   {len(list(LOCAL_DOWNLOAD_DIR.glob('*.json'))):,}")
    print("=" * 60)


if __name__ == "__main__":
    main()
