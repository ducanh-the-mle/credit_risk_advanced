
import os
from pyspark.sql import SparkSession


class CustomSparkSession:

    def __init__(self, app_name="JupyterSparkSession"):

        self.app_name = app_name

        # Docker service configuration
        self.master = os.getenv(
            "SPARK_MASTER",
            "spark://spark:7077"
        )

        self.minio_endpoint = os.getenv(
            "MINIO_ENDPOINT",
            "http://minio:9000"
        )

        self.access_key = os.getenv("AWS_ACCESS_KEY_ID")
        self.secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")

    def get_session(self):

        spark = (
            SparkSession.builder
            .appName(self.app_name)
            .master(self.master)

            # MinIO / S3A
            .config(
                "spark.hadoop.fs.s3a.endpoint",
                self.minio_endpoint
            )
            .config(
                "spark.hadoop.fs.s3a.access.key",
                self.access_key
            )
            .config(
                "spark.hadoop.fs.s3a.secret.key",
                self.secret_key
            )
            .config(
                "spark.hadoop.fs.s3a.path.style.access",
                "true"
            )
            .config(
                "spark.hadoop.fs.s3a.connection.ssl.enabled",
                "false"
            )
            .config(
                "spark.hadoop.fs.s3a.impl",
                "org.apache.hadoop.fs.s3a.S3AFileSystem"
            )

            # Basic Spark settings
            .config("spark.sql.shuffle.partitions", "8")
            .config("spark.driver.host", "jupyter")
            .config("spark.driver.bindAddress", "0.0.0.0")

            .getOrCreate()
        )

        return spark

    @staticmethod
    def stop(spark):
        spark.stop()
