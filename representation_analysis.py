from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score
import umap
import ast
import re
from sklearn.metrics import pairwise_distances
from tqdm.auto import tqdm

DATASETS = ["BGL", "Liberty"]
ENCODERS = ["author", "reproduced", "bert", "sbert", "bge", "qwen"]
EMBEDDINGS = ["encoder", "projector"]

RANDOM_SEED = 42

### New
TRAIN_PATHS = {
    "BGL": "/content/drive/MyDrive/LogLLM/BGL/bgl_train.csv",
    "Liberty": "/content/drive/MyDrive/LogLLM/Liberty/train.csv"
}

DELIMITER = " ;-; "
N_BOOTSTRAP = 5000

patterns = [
    r'True',
    r'true',
    r'False',
    r'false',
    r'\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion)\b',
    r'\b(Mon|Monday|Tue|Tuesday|Wed|Wednesday|Thu|Thursday|Fri|Friday|Sat|Saturday|Sun|Sunday)\b',
    r'\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(\d{1,2})\s+\b',
    r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(:\d{1,5})?',
    r'([0-9A-Fa-f]{2}:){11}[0-9A-Fa-f]{2}',
    r'([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}',
    r'[a-zA-Z0-9]*[:\.]*([/\\]+[^/\\\s\[\]]+)+[/\\]*',
    r'\b[0-9a-fA-F]{8}\b',
    r'\b[0-9a-fA-F]{10}\b',
    r'(\w+[\w\.]*)@(\w+[\w\.]*)\-(\w+[\w\.]*)',
    r'(\w+[\w\.]*)@(\w+[\w\.]*)',
    r'[a-zA-Z\.\:\-\_]*\d[a-zA-Z0-9\.\:\-\_]*',
]

combined_pattern = '|'.join(patterns)

def replace_patterns(text):
    text = re.sub(r'[\.]{3,}', '.. ', text)
    text = re.sub(combined_pattern, '<*>', text)
    return text

def load_training_messages(dataset_name):
    train_path = TRAIN_PATHS[dataset_name]
    df = pd.read_csv(train_path)

    required_columns = {"Content", "item_Label"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"{dataset_name} training CSV is missing columns: {missing_columns}")

    train_messages = []

    for window_id, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing {dataset_name} training data"):
        window_logs = str(row["Content"]).split(DELIMITER)
        item_labels = ast.literal_eval(row["item_Label"])
        item_labels = [int(label) for label in item_labels]

        if len(window_logs) != len(item_labels):
            raise ValueError(f"{dataset_name}, window {window_id}: {len(window_logs)} logs but {len(item_labels)} labels.")

        for log in window_logs:
            normalized_log = replace_patterns(log)
            train_messages.append(normalized_log)

    train_messages = set(train_messages)

    print(f"\n{dataset_name} training data:")
    print(f"  Unique normalized messages: {len(train_messages):,}")

    return train_messages

def split_seen_unseen(X, y, content, train_messages):
    seen_mask = np.array([message in train_messages for message in content])
    unseen_mask = ~seen_mask

    groups = {
        "all": {
            "X": X,
            "y": y
        },
        "seen": {
            "X": X[seen_mask],
            "y": y[seen_mask]
        },
        "unseen": {
            "X": X[unseen_mask],
            "y": y[unseen_mask]
        }
    }

    print("\nSeen vs unseen message distribution:")

    for group_name, group_data in groups.items():
        group_y = group_data["y"]

        normal_count = np.sum(group_y == 0)
        anomaly_count = np.sum(group_y == 1)

        print(
            f"  {group_name.capitalize():8s}: "
            f"{len(group_y):5d} messages | "
            f"Normal: {normal_count:5d} | "
            f"Anomalous: {anomaly_count:5d}"
        )

    return groups, seen_mask, unseen_mask

def bootstrap_silhouette(distance_matrix, y, n_bootstrap=N_BOOTSTRAP, seed=RANDOM_SEED):
    unique_labels, counts = np.unique(y, return_counts=True)

    if len(unique_labels) < 2 or np.min(counts) < 2:
        return {
            "silhouette": np.nan,
            "bootstrap_mean": np.nan,
            "bootstrap_std": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan
        }

    # Original silhouette score
    original_score = silhouette_score(distance_matrix, y, metric="precomputed")

    rng = np.random.default_rng(seed)

    # Indices for each class
    class_indices = {label: np.where(y == label)[0] for label in unique_labels}

    bootstrap_scores = []

    for _ in range(n_bootstrap):
        sampled_indices = []

        # Stratified sampling with replacement
        for label in unique_labels:
            indices = class_indices[label]
            sampled = rng.choice(indices, size=len(indices), replace=True)
            sampled_indices.append(sampled)

        sampled_indices = np.concatenate(sampled_indices)
        sampled_labels = y[sampled_indices]
        sampled_distances = distance_matrix[np.ix_(sampled_indices, sampled_indices)]
        score = silhouette_score(sampled_distances, sampled_labels, metric="precomputed")

        bootstrap_scores.append(score)

    bootstrap_scores = np.asarray(bootstrap_scores)

    return {
        "silhouette": original_score,
        "bootstrap_mean": np.mean(bootstrap_scores),
        "bootstrap_std": np.std(bootstrap_scores, ddof=1),
        "ci_lower": np.percentile(bootstrap_scores, 2.5),
        "ci_upper": np.percentile(bootstrap_scores, 97.5)
    }
###

def load_embeddings(dataset_name, encoder_name, embedding):
    data_dir = Path(f"/content/drive/MyDrive/LogLLM/{dataset_name}/representation_analysis")
    file_path = (data_dir / encoder_name / embedding / "test_embeddings.npz")

    if not file_path.exists():
        raise FileNotFoundError(f"Missing embedding file: {file_path}")

    with np.load(file_path, allow_pickle=True) as data:
        required_keys = {"embeddings", "labels", "content"}
        missing_keys = required_keys - set(data.files)
        if missing_keys:
            raise ValueError(f"{file_path} is missing keys: {missing_keys}")

        X = np.asarray(data["embeddings"], dtype=np.float32)
        y_raw = np.asarray(data["labels"])
        content = np.asarray(data["content"]).astype(str)

    if X.ndim != 2:
        raise ValueError(f"{encoder_name}/{embedding}: embeddings must be 2D, got {X.shape}")
    if y_raw.ndim != 1:
        raise ValueError(f"{encoder_name}/{embedding}: labels must be 1D, got {y_raw.shape}")
    if not (len(X) == len(y_raw) == len(content)):
        raise ValueError(f"{encoder_name}/{embedding}: row count mismatch: X={len(X)}, y={len(y_raw)}, content={len(content)}")

    y_numeric = pd.to_numeric(pd.Series(y_raw), errors="raise").to_numpy(dtype=np.float64)

    if not np.all(np.isfinite(y_numeric)):
        raise ValueError(f"{encoder_name}/{embedding}: labels contain NaN or infinite values.")
    if not np.all(y_numeric == np.floor(y_numeric)):
        raise ValueError(f"{encoder_name}/{embedding}: labels must be integers.")

    y = y_numeric.astype(np.int64)

    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError(f"{encoder_name}/{embedding}: expected binary labels 0 and 1.")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{encoder_name}/{embedding}: embeddings contain NaN or infinite values.")
    if len(np.unique(content)) != len(content):
        raise ValueError(
            f"{encoder_name}/{embedding}: duplicate log messages detected."
        )

    return X, y, content

def validate_embeddings(dataset_name, datasets):
    reference = None
    for embedding in EMBEDDINGS:
        for encoder_name in ENCODERS:
            print(f"Loading {encoder_name} - {embedding}...")
            X, y, content = load_embeddings(dataset_name, encoder_name, embedding)
            if reference is None:
                reference = {
                    "content": content,
                    "labels": y
                }
            else:
                if not np.array_equal(content, reference["content"]):
                    raise ValueError(f"{encoder_name}/{embedding}: content/order differs from the reference.")
                if not np.array_equal(y, reference["labels"]):
                    raise ValueError(f"{encoder_name}/{embedding}: labels differ from the reference.")

            datasets[(encoder_name, embedding)] = {
                "X": X,
                "y": y,
                "content": content
            }

            print(f"Shape: {X.shape}, Normal: {(y == 0).sum()}, Anomalous: {(y == 1).sum()}")
    print("\nAll embedding files loaded and validated.")

def calculate_norms(X, y):
    norms = np.linalg.norm(X, axis=1)
    results = {}

    for label, class_name in [(0, "normal"), (1, "anomalous")]:
        class_norms = norms[y == label]
        results[f"{class_name}_norm_mean"] = np.mean(class_norms)
        results[f"{class_name}_norm_std"] = np.std(class_norms)
        results[f"{class_name}_norm_median"] = np.median(class_norms)
        results[f"{class_name}_norm_min"] = np.min(class_norms)
        results[f"{class_name}_norm_max"] = np.max(class_norms)

    results["overall_norm_mean"] = np.mean(norms)
    results["overall_norm_std"] = np.std(norms)
    results["overall_norm_median"] = np.median(norms)

    return norms, results

# newer: mean centering
def mean_center_embeddings(X):
    mean_embedding = np.mean(X, axis=0)
    X_centered = X - mean_embedding

    return X_centered, mean_embedding

'''
def plot_norms(norms, y, dataset_name, encoder_name, embedding, output_dir):
    plt.figure(figsize=(7, 5))
    plt.boxplot([norms[y == 0], norms[y == 1]], tick_labels=["Normal", "Anomalous"])

    plt.title(f"{dataset_name} - {encoder_name} - {embedding}")
    plt.ylabel("Embedding L2 Norm")
    plt.tight_layout()

    plt.savefig(output_dir / f"norms_{encoder_name}_{embedding}.png", dpi=300, bbox_inches="tight")
    plt.close()
'''

# Calculate cosine similarities in batches to reduce RAM usage
def calculate_pair_similarities(X_normalized, first_idx, second_idx, batch_size=5000):
    similarities = np.empty(len(first_idx), dtype=np.float32)

    for start in range(0, len(first_idx), batch_size):
        end = min(start + batch_size, len(first_idx))
        first = X_normalized[first_idx[start:end]]
        second = X_normalized[second_idx[start:end]]

        # Calculate row-wise dot products without creating another large array
        similarities[start:end] = np.einsum("ij,ij->i", first, second)

    return similarities

def sample_within_class_cosine(X_normalized, indices):
    n_samples = len(indices)
    if n_samples < 2:
        return np.array([])

    first_idx, second_idx = np.triu_indices(n_samples, k=1)
    first_idx = indices[first_idx]
    second_idx = indices[second_idx]

    return calculate_pair_similarities(X_normalized, first_idx, second_idx)

def sample_between_class_cosine(X_normalized, indices_a, indices_b):
    if len(indices_a) == 0 or len(indices_b) == 0:
        return np.array([])

    first_idx = np.repeat(indices_a, len(indices_b))
    second_idx = np.tile(indices_b, len(indices_a))

    return calculate_pair_similarities(X_normalized, first_idx, second_idx)

def cosine_summary(similarities, name):
    if len(similarities) == 0:
        return {
            f"{name}_cosine_mean": np.nan,
            f"{name}_cosine_std": np.nan,
            f"{name}_cosine_median": np.nan
        }

    return {
        f"{name}_cosine_mean": np.mean(similarities),
        f"{name}_cosine_std": np.std(similarities),
        f"{name}_cosine_median": np.median(similarities)
    }

def calculate_cosine_similarity(X, y):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X_normalized = X / np.maximum(norms, 1e-12)

    normal_indices = np.where(y == 0)[0]
    anomalous_indices = np.where(y == 1)[0]

    normal_normal = sample_within_class_cosine(X_normalized, normal_indices)
    anomalous_anomalous = sample_within_class_cosine(X_normalized, anomalous_indices)
    normal_anomalous = sample_between_class_cosine(X_normalized, normal_indices, anomalous_indices)

    results = {}
    results.update(cosine_summary(normal_normal, "normal_normal"))
    results.update(cosine_summary(anomalous_anomalous, "anomalous_anomalous"))
    results.update(cosine_summary(normal_anomalous, "normal_anomalous"))

    return results

'''
# Silhouette score (OLD)
def calculate_silhouette(X, y):
    unique_labels, counts = np.unique(y, return_counts=True)
    if len(unique_labels) < 2 or np.min(counts) < 2:
        return np.nan

    score = silhouette_score(
        X,
        y,
        metric="cosine",
        random_state=RANDOM_SEED
    )

    return score
'''

# UMAP visualization
def generate_umap(X, y, content, dataset_name, encoder_name, embedding, output_dir):
    n_samples = len(X)
    if n_samples < 4:
        raise ValueError(f"Not enough samples for UMAP: {n_samples}")
    n_neighbors = min(15, n_samples - 1)

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=0.1,
        metric="cosine",
        random_state=RANDOM_SEED
    )

    X_umap = reducer.fit_transform(X)

    # Plot
    plt.figure(figsize=(8, 6))

    normal_mask = y == 0
    anomalous_mask = y == 1

    plt.scatter(
        X_umap[normal_mask, 0],
        X_umap[normal_mask, 1],
        label="Normal",
        alpha=0.6,
        s=15
    )
    plt.scatter(
        X_umap[anomalous_mask, 0],
        X_umap[anomalous_mask, 1],
        label="Anomalous",
        alpha=0.7,
        s=20
    )
    plt.title(f"{dataset_name} - {encoder_name} - {embedding}")
    plt.xlabel("UMAP 1")
    plt.ylabel("UMAP 2")
    plt.legend()
    plt.tight_layout()
    plot_path = output_dir / (f"umap_{encoder_name}_{embedding}.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    return X_umap

# Run all analyses
def run_analysis(dataset_name, datasets, train_messages):
    results = []
    output_dir = Path(f"/content/drive/MyDrive/LogLLM/{dataset_name}/representation_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)

    for embedding in EMBEDDINGS:
        for encoder_name in ENCODERS:
            print("\n" + "=" * 70)
            print(f"Dataset: {dataset_name}")
            print(f"Encoder: {encoder_name}")
            print(f"Embedding: {embedding}")
            print("=" * 70)

            data = datasets[(encoder_name, embedding)]
            X = data["X"]
            y = data["y"]
            content = data["content"]

            print(f"Samples: {len(X)}")
            print(f"Embedding dimension: {X.shape[1]}")

            # Embedding norm
            norms, norm_results = calculate_norms(X, y)
            # plot_norms(norms, y, dataset_name, encoder_name, embedding, output_dir)

            # Cosine similarity
            cosine_results = calculate_cosine_similarity(X, y)

            # newer: mean centering
            centered_norm_results = {}
            centered_cosine_results = {}

            if embedding == "projector":
                X_centered, mean_embedding = mean_center_embeddings(X)

                # Norms after mean-centering
                _, centered_norm_results = calculate_norms(X_centered, y)

                # Cosine similarities after mean-centering
                centered_cosine_results = calculate_cosine_similarity(X_centered, y)

                print("\nMean-centering analysis:")
                print(f"  Mean vector norm: {np.linalg.norm(mean_embedding):.4f}")
                print(
                    f"  Original overall mean norm: "
                    f"{norm_results['overall_norm_mean']:.4f}"
                )
                print(
                    f"  Centered overall mean norm: "
                    f"{centered_norm_results['overall_norm_mean']:.4f}"
                )

            '''
            # Silhouette score (OLD)
            silhouette = calculate_silhouette(X, y)
            print(f"Silhouette score: {silhouette:.4f}")
            '''
            # New silhouette 
            groups, seen_mask, unseen_mask = split_seen_unseen(X, y, content, train_messages)
            print("\nCalculating cosine distance matrix...")
            distance_matrix = pairwise_distances(X, metric="cosine").astype(np.float32)
            silhouette_results = {}

            for group_name, group_data in groups.items():
                group_y = group_data["y"]

                # Obtain indices belonging to this group
                if group_name == "all":
                    group_indices = np.arange(len(y))
                elif group_name == "seen":
                    group_indices = np.where(seen_mask)[0]
                else:
                    group_indices = np.where(unseen_mask)[0]

                group_distances = distance_matrix[np.ix_(group_indices, group_indices)]

                print(f"\n{group_name.upper()} messages:")

                bootstrap_result = bootstrap_silhouette(
                    group_distances,
                    group_y,
                    n_bootstrap=N_BOOTSTRAP,
                    seed=RANDOM_SEED
                )

                silhouette_results[group_name] = bootstrap_result

                print(f"  Silhouette: {bootstrap_result['silhouette']:.4f}")
                print(f"  Bootstrap mean: {bootstrap_result['bootstrap_mean']:.4f}")
                print(f"  Bootstrap std: {bootstrap_result['bootstrap_std']:.4f}")
                print(f"  95% CI: [{bootstrap_result['ci_lower']:.4f}, {bootstrap_result['ci_upper']:.4f}]")

            del distance_matrix

            # UMAP
            # X_umap = generate_umap(X, y, content, dataset_name, encoder_name, embedding, output_dir)

            # Store results
            metrics = {
                "dataset": dataset_name,
                "encoder": encoder_name,
                "embedding": embedding,
                "embedding_dim": X.shape[1],
                "num_samples": len(X),
                "num_normal": int(np.sum(y == 0)),
                "num_anomalous": int(np.sum(y == 1)),
                #"silhouette_cosine": silhouette
                "silhouette_cosine": silhouette_results["all"]["silhouette"],
                "num_seen": len(groups["seen"]["y"]),
                "num_seen_normal": int(np.sum(groups["seen"]["y"] == 0)),
                "num_seen_anomalous": int(np.sum(groups["seen"]["y"] == 1)),

                "num_unseen": len(groups["unseen"]["y"]),
                "num_unseen_normal": int(np.sum(groups["unseen"]["y"] == 0)),
                "num_unseen_anomalous": int(np.sum(groups["unseen"]["y"] == 1))
            }

            for group_name, result in silhouette_results.items():
                for metric_name, value in result.items():
                    metrics[f"{group_name}_{metric_name}"] = value

            metrics.update(norm_results)
            metrics.update(cosine_results)

            # Store mean-centered results (only available for projector embeddings)
            metrics.update({
                f"centered_{key}": value
                for key, value in centered_norm_results.items()
            })

            metrics.update({
                f"centered_{key}": value
                for key, value in centered_cosine_results.items()
            })

            results.append(metrics)

    # Save comparison table
    results_df = pd.DataFrame(results)
    output_csv = output_dir / "representation_analysis_results.csv"
    results_df.to_csv(output_csv, index=False)

    print("\n\n" + "=" * 100)
    print(f"REPRESENTATION ANALYSIS — {dataset_name}")
    print("=" * 100)

    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    
    print(f"\nResults saved to:\n{output_csv}")
    return results_df

def main():
    all_results = []

    for dataset_name in DATASETS:
        print("\n" + "#" * 80)
        print(f"PROCESSING DATASET: {dataset_name}")
        print("#" * 80)

        datasets = {}
        train_messages = load_training_messages(dataset_name) # new

        validate_embeddings(dataset_name, datasets) # Load and validate all 12 embeddings for this dataset
        #results_df = run_analysis(dataset_name, datasets) 
        results_df = run_analysis(dataset_name, datasets, train_messages)
        all_results.append(results_df)

        del datasets

    # Combine BGL and Liberty results
    combined_results = pd.concat(all_results, ignore_index=True)
    combined_output = Path("/content/drive/MyDrive/LogLLM/representation_analysis_all_results.csv")
    combined_results.to_csv(combined_output, index=False)

    print("\nAll representation analyses completed.")
    print(f"Combined results saved to:\n{combined_output}")

if __name__ == "__main__":
    main()