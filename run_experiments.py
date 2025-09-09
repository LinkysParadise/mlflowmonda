# run_experiments.py
import time
import json
import argparse
import logging
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from joblib import dump
import kagglehub
import mlflow
import os
from preproc import spacy_pipeline
from tqdm import tqdm
import random

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

def measure_latency_predict(model_pipeline, texts, n_samples=200):
    logger.info("Measuring latency for predictions...")
    n = min(n_samples, len(texts))
    times = []
    for i in range(n):
        t = texts[i]
        t0 = time.perf_counter()
        _ = model_pipeline.predict([t])
        t1 = time.perf_counter()
        times.append(t1 - t0)
    logger.info("Latency measurement completed.")
    return float(np.mean(times)), float(np.std(times))

def run_single_experiment(config, X_train_raw, X_test_raw, y_train, y_test, mlflow_uri, experiment_name):
    logger.info(f"Starting experiment: {config['name']}")
    # 1) preprocess
    logger.info("Preprocessing data...")
    X_train = [spacy_pipeline(t,
                              do_lemmatize=config.get("do_lemmatize", False),
                              drop_stopwords=config.get("drop_stopwords", False),
                              keep_emojis=config.get("keep_emojis", False),
                              keep_punct=config.get("keep_punct", True),
                              do_normalize_elong=config.get("do_normalize_elong", False)) for t in X_train_raw]
    X_test = [spacy_pipeline(t,
                             do_lemmatize=config.get("do_lemmatize", False),
                             drop_stopwords=config.get("drop_stopwords", False),
                             keep_emojis=config.get("keep_emojis", False),
                             keep_punct=config.get("keep_punct", True),
                             do_normalize_elong=config.get("do_normalize_elong", False)) for t in X_test_raw]

    # 2) vectorize
    logger.info("Vectorizing data using TF-IDF...")
    vectorizer = TfidfVectorizer(ngram_range=(1,1), max_features=30000)
    Xtr = vectorizer.fit_transform(X_train)
    Xte = vectorizer.transform(X_test)

    # 3) model training
    logger.info("Training Logistic Regression model...")
    clf = LogisticRegression(max_iter=1000, random_state=SEED, n_jobs=-1)
    clf.fit(Xtr, y_train)
    y_pred = clf.predict(Xte)

    # 4) metrics
    logger.info("Calculating evaluation metrics...")
    f1 = f1_score(y_test, y_pred, average="macro")
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_test, y_pred, average="macro", zero_division=0)

    # 5) latency
    logger.info("Measuring latency for the pipeline...")
    class PipelineWrapper:
        def __init__(self, vectorizer, clf):
            self.vec = vectorizer
            self.clf = clf
        def predict(self, texts):
            return self.clf.predict(self.vec.transform(texts))

    wrapper = PipelineWrapper(vectorizer, clf)
    lat_mean, lat_std = measure_latency_predict(wrapper, X_test_raw, n_samples=200)

    # 6) MLflow logging
    logger.info("Logging metrics and artifacts to MLflow...")
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run():
        mlflow.log_params(config)
        mlflow.log_param("vectorizer", "tfidf_unigram")
        mlflow.log_metric("f1_macro", f1)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision_macro", prec)
        mlflow.log_metric("recall_macro", rec)
        mlflow.log_metric("latency_mean_s", lat_mean)
        mlflow.log_metric("latency_std_s", lat_std)

        # artifacts: save model and vectorizer and config
        os.makedirs("artifacts", exist_ok=True)
        dump(clf, "artifacts/model.joblib")
        dump(vectorizer, "artifacts/vectorizer.joblib")
        with open("artifacts/config.json", "w") as fh:
            json.dump(config, fh, indent=2)
        mlflow.log_artifacts("./artifacts")

    logger.info(f"Experiment {config['name']} completed.")
    return {"config": config, "f1_macro": f1, "accuracy": acc, "precision_macro": prec, "recall_macro": rec,
            "latency_mean_s": lat_mean, "latency_std_s": lat_std}

def main(args):
    logger.info("Starting main process...")
    mlflow_uri = args.mlflow_uri
    exp_name = args.experiment_name
    top_k = args.top_k

    # load dataset
    logger.info("Uploading dataset...")
    path = "training.1600000.processed.noemoticon.csv"
    
    logger.info(f"Loading dataset from path: {path}")
    df = pd.read_csv(path, encoding="latin-1", header=None, names=["sentiment", "id", "date", "query", "user", "text"])
    
    if "text" not in df.columns:
        raise RuntimeError("No 'text' column found in dataset; revise.")
    df = df.rename(columns={col: col.lower() for col in df.columns})
    if df['sentiment'].max() == 4:
        df['sentiment'] = df['sentiment'].map({0:0, 2:1, 4:2}) if 2 in df['sentiment'].unique() else df['sentiment'].map({0:0, 4:1})
    df['sentiment'] = df['sentiment'].apply(lambda x: 1 if x==4 else (0 if x==0 else x))

    X = df['text'].astype(str).tolist()
    y = df['sentiment'].astype(int).tolist()

    # stratified split
    logger.info("Splitting dataset into training and testing sets...")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    # define experiment configurations
    logger.info("Defining experiment configurations...")
    configs = []
    baseline = {
        "name": "B_baseline",
        "do_lemmatize": False,
        "drop_stopwords": False,
        "keep_emojis": False,
        "keep_punct": True,
        "do_normalize_elong": False
    }
    # configs.append(baseline)
    # configs.append({**baseline, "name": "H1_lemmatize_on", "do_lemmatize": True})
    # configs.append({**baseline, "name": "H2_stopwords_drop", "drop_stopwords": True})
    # configs.append({**baseline, "name": "H3_emojis_translate", "keep_emojis": True})
    # configs.append({**baseline, "name": "H4_punct_drop", "keep_punct": False})
    configs.append({**baseline, "name": "H5_elong_normalize", "do_normalize_elong": True})

    results = []
    for cfg in configs:
        logger.info(f"Running experiment: {cfg['name']}")
        res = run_single_experiment(cfg, X_train_raw, X_test_raw, y_train, y_test, mlflow_uri, exp_name)
        res["name"] = cfg["name"]
        results.append(res)
        pd.DataFrame(results).to_csv("results_preproc_phase.csv", index=False)

    # select top-k by f1_macro
    logger.info("Selecting top-k configurations by F1-macro...")
    df_res = pd.DataFrame(results).sort_values("f1_macro", ascending=False).reset_index(drop=True)
    topk = df_res.head(top_k)
    logger.info("Top-k configurations:")
    logger.info(topk[["name", "f1_macro", "accuracy"]])

    # save final results
    df_res.to_csv("results_preproc_phase_full.csv", index=False)
    logger.info("Finished. Results saved to results_preproc_phase_full.csv")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlflow-uri", type=str, default="http://127.0.0.1:5000", help="MLflow tracking URI")
    parser.add_argument("--experiment-name", type=str, default="sentiment140_ablation_preproc", help="MLflow experiment name")
    parser.add_argument("--top-k", type=int, default=3, help="Top k configurations to select")
    args = parser.parse_args()
    main(args)
