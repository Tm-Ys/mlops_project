import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "common"))

import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType
from utils import get_tokenizer, load_csv, CLASSES, ARTIFACTS_DIR
from evaluate import evaluate


def main():
    spark = SparkSession.builder \
        .appName("TopicClassification-Inference") \
        .master("local[*]") \
        .config("spark.executor.memory", "2g") \
        .config("spark.driver.memory", "2g") \
        .config("spark.python.worker.reuse", "false") \
        .config("spark.sql.execution.arrow.pyspark.enabled", "false") \
        .getOrCreate()

    tok = get_tokenizer()
    test = load_csv("test")
    test["bpe_text"] = [" ".join(tok.tokenize(t)) for t in test["text"]]

    schema = StructType([
        StructField("bpe_text", StringType(), True),
        StructField("label", StringType(), True),
    ])
    test_sdf = spark.createDataFrame(test[["bpe_text", "label"]], schema)

    try:
        model_path = os.path.join(ARTIFACTS_DIR, "spark_model")
        from pyspark.ml import PipelineModel
        model = PipelineModel.load(model_path)

        start = time.perf_counter()
        predictions = model.transform(test_sdf)
        preds_local = predictions.select("label", "predicted_label").collect()
        batch_time = time.perf_counter() - start
        n_samples = len(preds_local)
        print(f"Batch inference ({n_samples} samples): {batch_time:.4f}s ({batch_time/n_samples*1000:.2f}ms per sample)")

        y_true = [r["label"] for r in preds_local]
        y_pred = [r["predicted_label"] for r in preds_local]
        metrics = evaluate(y_true, y_pred)
        print(f"Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1_macro']:.4f}")

    except Exception as e:
        print(f"(Skipping model load due to HADOOP_HOME issue: {e})")
        print("Using in-memory pipeline transform instead...")
        from pyspark.ml.feature import Tokenizer, HashingTF, IDF, StringIndexer, IndexToString
        from pyspark.ml.classification import LogisticRegression
        from pyspark.ml import Pipeline

        tokenizer = Tokenizer(inputCol="bpe_text", outputCol="words")
        hashingTF = HashingTF(inputCol="words", outputCol="rawFeatures", numFeatures=5000)
        idf = IDF(inputCol="rawFeatures", outputCol="features")
        labelIndexer = StringIndexer(inputCol="label", outputCol="label_index").setHandleInvalid("keep")
        lr = LogisticRegression(maxIter=100, regParam=0.01, family="multinomial", featuresCol="features", labelCol="label_index")
        labelIndexerModel = labelIndexer.fit(test_sdf)
        labels = labelIndexerModel.labels
        labelConverter = IndexToString(inputCol="prediction", outputCol="predicted_label", labels=labels)
        pipeline = Pipeline(stages=[tokenizer, hashingTF, idf, labelIndexerModel, lr, labelConverter])

        train = load_csv("train")
        train["bpe_text"] = [" ".join(tok.tokenize(t)) for t in train["text"]]
        train_sdf = spark.createDataFrame(train[["bpe_text", "label"]], schema)
        model = pipeline.fit(train_sdf)

        start = time.perf_counter()
        predictions = model.transform(test_sdf)
        preds_local = predictions.select("label", "predicted_label").collect()
        batch_time = time.perf_counter() - start
        n_samples = len(preds_local)
        print(f"Batch inference (retrain + eval, {n_samples} samples): {batch_time:.4f}s")

        y_true = [r["label"] for r in preds_local]
        y_pred = [r["predicted_label"] for r in preds_local]
        metrics = evaluate(y_true, y_pred)
        print(f"Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1_macro']:.4f}")

    spark.stop()


if __name__ == "__main__":
    main()
