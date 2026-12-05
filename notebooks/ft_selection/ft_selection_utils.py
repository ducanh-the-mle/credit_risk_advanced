from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    NumericType,
    FloatType,
    DoubleType
)


def feature_selection_profile(
    df: DataFrame,
    target: str,
    feature_cols: list = None,
    num_bins: int = 10,
    max_categories: int = 100,
    smoothing: float = 0.5,
    relative_error: float = 0.01
) -> DataFrame:
    """
    Calculate IV, null percentage and concentration
    for each feature in a binary classification dataset.

    Target convention:
        0 = Good
        1 = Bad

    Concentration:
        Numeric   -> Largest quantile-bin share
        Categorical -> Largest category share

    IV includes missing values as a separate group.
    """

    # --------------------------------------------------
    # 1. Validate input
    # --------------------------------------------------

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found.")

    if feature_cols is None:
        feature_cols = [c for c in df.columns if c != target]

    feature_cols = list(dict.fromkeys(feature_cols))

    missing_cols = set(feature_cols) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Features not found: {missing_cols}")

    if target in feature_cols:
        raise ValueError("Target cannot be included as a feature.")

    if num_bins < 1 or max_categories < 1:
        raise ValueError("num_bins and max_categories must be positive.")

    # Exclude rows with missing targets
    base_df = df.filter(F.col(target).isNotNull())

    # Validate binary target
    labels = [
        r[0]
        for r in base_df.select(target)
        .distinct()
        .limit(3)
        .collect()
    ]

    if set(labels) != {0, 1}:
        raise ValueError(
            f"Target must contain both binary labels 0 and 1. "
            f"Found: {labels}"
        )

    target_counts = base_df.agg(
        F.sum(F.when(F.col(target) == 0, 1).otherwise(0)).alias("good"),
        F.sum(F.when(F.col(target) == 1, 1).otherwise(0)).alias("bad")
    ).first()

    total_good = target_counts["good"]
    total_bad = target_counts["bad"]

    results = []

    # --------------------------------------------------
    # 2. Loop through features
    # --------------------------------------------------

    for feature in feature_cols:

        dtype = df.schema[feature].dataType
        is_numeric = isinstance(dtype, NumericType)

        feature_df = base_df.select(
            F.col(feature).alias("_feature"),
            F.col(target).cast("int").alias("_target")
        )

        missing_condition = F.col("_feature").isNull()

        if isinstance(dtype, (FloatType, DoubleType)):
            missing_condition = (
                missing_condition | F.isnan(F.col("_feature"))
            )

        # Null percentage
        null_count = feature_df.filter(missing_condition).count()
        total_count = feature_df.count()

        null_pct = null_count / total_count * 100

        # --------------------------------------------------
        # 3. Create feature buckets
        # --------------------------------------------------

        if is_numeric:

            # Approximate quantile boundaries
            values = (
                feature_df
                .filter(~missing_condition)
                .select(F.col("_feature").cast("double").alias("_x"))
            )

            quantiles = values.approxQuantile(
                "_x",
                [i / num_bins for i in range(num_bins + 1)],
                relative_error
            )

            edges = sorted(set(quantiles))

            if len(edges) <= 1:
                bucket_expr = (
                    F.when(missing_condition, "__MISSING__")
                    .otherwise("BIN_01")
                )
            else:
                bucket_expr = F.when(
                    missing_condition, "__MISSING__"
                )

                for i in range(1, len(edges)):
                    bucket_expr = bucket_expr.when(
                        F.col("_feature").cast("double") <= edges[i],
                        f"BIN_{i:02d}"
                    )

                bucket_expr = bucket_expr.otherwise(
                    f"BIN_{len(edges) - 1:02d}"
                )

        else:

            # Keep top categories, group remaining into OTHER
            top_categories = [
                r[0]
                for r in (
                    feature_df
                    .filter(~missing_condition)
                    .groupBy("_feature")
                    .count()
                    .orderBy(F.desc("count"))
                    .limit(max_categories)
                    .select("_feature")
                    .collect()
                )
            ]

            bucket_expr = (
                F.when(missing_condition, "__MISSING__")
                .when(
                    F.col("_feature").cast("string").isin(top_categories),
                    F.col("_feature").cast("string")
                )
                .otherwise("__OTHER__")
            )

        bucketed = feature_df.withColumn(
            "_bucket",
            bucket_expr
        )

        # --------------------------------------------------
        # 4. Calculate Good / Bad distribution
        # --------------------------------------------------

        grouped = (
            bucketed
            .groupBy("_bucket")
            .agg(
                F.sum(
                    F.when(F.col("_target") == 0, 1).otherwise(0)
                ).alias("good"),
                F.sum(
                    F.when(F.col("_target") == 1, 1).otherwise(0)
                ).alias("bad"),
                F.count("*").alias("count")
            )
            .collect()
        )

        # --------------------------------------------------
        # 5. Calculate IV
        # --------------------------------------------------

        n_groups = len(grouped)
        iv = 0.0

        for row in grouped:

            good_dist = (
                row["good"] + smoothing
            ) / (
                total_good + smoothing * n_groups
            )

            bad_dist = (
                row["bad"] + smoothing
            ) / (
                total_bad + smoothing * n_groups
            )

            woe = __import__("math").log(
                good_dist / bad_dist
            )

            iv += (good_dist - bad_dist) * woe

        # --------------------------------------------------
        # 6. Calculate concentration
        # --------------------------------------------------

        non_missing_groups = [
            row for row in grouped
            if row["_bucket"] != "__MISSING__"
        ]

        non_missing_count = total_count - null_count

        if non_missing_count > 0 and non_missing_groups:
            concentration = (
                max(row["count"] for row in non_missing_groups)
                / non_missing_count
            ) * 100
        else:
            concentration = 0.0

        # --------------------------------------------------
        # 7. Store results
        # --------------------------------------------------

        results.append({
            "feature": feature,
            "data_type": str(dtype),
            "iv": float(iv),
            "null_pct": float(null_pct),
            "concentration": float(concentration)
        })

    # --------------------------------------------------
    # 8. Return profiling DataFrame
    # --------------------------------------------------

    return (
        df.sparkSession.createDataFrame(results)
        .orderBy(F.desc("iv"))
    )
