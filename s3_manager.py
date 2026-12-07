import os
import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv

load_dotenv()


class S3Manager:
    def __init__(self):
        self.bucket_name = os.getenv("S3_BUCKET_NAME")
        # self.region = os.getenv("AWS_DEFAULT_REGION", "ap-south-1")
        self.region = os.getenv("AWS_DEFAULT_REGION") or os.getenv("AWS_REGION") or "ap-south-1"
        self.s3_client = boto3.client(
            "s3",
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            region_name=self.region,
        )

    def upload_file(self, local_path: str, s3_key: str) -> bool:
        if not os.path.exists(local_path):
            print(f"[ERROR] Local file not found: {local_path}")
            return False
        try:
            self.s3_client.upload_file(local_path, self.bucket_name, s3_key)
            print(f"[SUCCESS] Uploaded {local_path} -> s3://{self.bucket_name}/{s3_key}")
            return True
        except ClientError as e:
            print(f"[ERROR] Failed to upload to S3: {e}")
            return False

    def download_file(self, s3_key: str, local_path: str) -> bool:
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        try:
            self.s3_client.download_file(self.bucket_name, s3_key, local_path)
            print(f"[SUCCESS] Downloaded s3://{self.bucket_name}/{s3_key} -> {local_path}")
            return True
        except ClientError as e:
            print(f"[ERROR] Failed to download from S3: {e}")
            return False

    def ensure_dataset_available(
        self,
        local_path: str = "data/financebench_merged.jsonl",
        s3_key: str = "raw-data/financebench_merged.jsonl",
    ) -> bool:
        if os.path.exists(local_path):
            print(f"[INFO] Local dataset verified at {local_path}")
            return True
        print("[INFO] Local dataset missing. Fetching from S3...")
        return self.download_file(s3_key, local_path)


if __name__ == "__main__":
    manager = S3Manager()
    local_dataset = "data/financebench_merged.jsonl"
    s3_dataset_key = "raw-data/financebench_merged.jsonl"
    manager.upload_file(local_dataset, s3_dataset_key)
