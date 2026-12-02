
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

# ============================================================
# Configuration
# ============================================================

DATASETS = ["BGL", "Liberty"]
ENCODERS = ["author", "reproduced", "bert", "sbert", "bge", "qwen"]

BASE_DIR = Path("/content/drive/MyDrive/LogLLM")

# Initial-run projector checkpoint locations
PROJECTOR_PATHS = {
    "author": lambda dataset: (
        Path(__file__).parent / f"ft_model_{dataset}" / "projector.pt"
    ),
    "reproduced": lambda dataset: (
        BASE_DIR / "results" / f"ft_model_{dataset}" / "projector.pt"
    ),
    "bert": lambda dataset: (
        BASE_DIR / "results" / f"ft_model_{dataset}_bert" / "projector.pt"
    ),
    "sbert": lambda dataset: (
        BASE_DIR / "results" / f"ft_model_{dataset}_mpnet" / "projector.pt"
    ),
    "bge": lambda dataset: (
        BASE_DIR / "results" / f"ft_model_{dataset}_bgem3" / "projector.pt"
    ),
    "qwen": lambda dataset: (
        BASE_DIR / "results" / f"ft_model_{dataset}_qwen" / "projector.pt"
    )
}

# ============================================================
# Main processing
# ============================================================

def process_embeddings(dataset, encoder_name):

    print("\n" + "=" * 65)
    print(f"Dataset: {dataset} | Encoder: {encoder_name}")
    print("=" * 65)

    # Existing encoder embeddings
    input_path = (
        BASE_DIR / dataset / "representation_analysis"
        / encoder_name / "encoder" / "test_embeddings.npz"
    )

    # Projector checkpoint
    projector_path = PROJECTOR_PATHS[encoder_name](dataset)

    # Output directory
    output_dir = (
        BASE_DIR / dataset / "representation_analysis"
        / encoder_name / "projector_no_bias"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "test_embeddings.npz"

    # Check files
    if not input_path.exists():
        raise FileNotFoundError(f"Missing encoder embeddings: {input_path}")

    if not projector_path.exists():
        raise FileNotFoundError(f"Missing projector checkpoint: {projector_path}")

    # --------------------------------------------------------
    # 1. Load existing encoder embeddings
    # --------------------------------------------------------

    data = np.load(input_path)

    embeddings = torch.tensor(
        data["embeddings"],
        dtype=torch.float32
    )

    labels = data["labels"]
    content = data["content"]

    print(f"Input embedding shape: {embeddings.shape}")

    # --------------------------------------------------------
    # 2. Load trained projector
    # --------------------------------------------------------

    projector_state = torch.load(
        projector_path,
        map_location="cpu",
        weights_only=True
    )

    input_dim = projector_state["weight"].shape[1]
    output_dim = projector_state["weight"].shape[0]

    if embeddings.shape[1] != input_dim:
        raise ValueError(
            f"Dimension mismatch: embeddings={embeddings.shape[1]}, "
            f"projector input={input_dim}"
        )

    projector = torch.nn.Linear(input_dim, output_dim)

    projector.load_state_dict(projector_state)
    projector.eval()

    print(f"Projector dimensions: {input_dim} -> {output_dim}")
    print(f"Bias exists: {projector.bias is not None}")

    # --------------------------------------------------------
    # 3. Apply projector WITHOUT bias
    # --------------------------------------------------------

    with torch.no_grad():
        embeddings_no_bias = F.linear(
            embeddings,
            projector.weight,
            bias=None
        )

    embeddings_no_bias = embeddings_no_bias.numpy()

    print(f"Output embedding shape: {embeddings_no_bias.shape}")

    # --------------------------------------------------------
    # 4. Save embeddings
    # --------------------------------------------------------

    np.savez_compressed(
        output_path,
        embeddings=embeddings_no_bias,
        labels=labels,
        content=content
    )

    print(f"Saved to: {output_path}")

    # --------------------------------------------------------
    # 5. Verify output
    # --------------------------------------------------------

    # Confirm that adding the bias reconstructs the original
    with torch.no_grad():
        reconstructed = (
            torch.from_numpy(embeddings_no_bias)
            + projector.bias
        )

    print(
        "Bias reconstruction check:",
        torch.allclose(
            reconstructed,
            F.linear(
                embeddings,
                projector.weight,
                bias=projector.bias
            ),
            atol=1e-5
        )
    )

    print("Completed successfully.")

# ============================================================
# Run all datasets and encoders
# ============================================================

for dataset in DATASETS:
    for encoder_name in ENCODERS:
        process_embeddings(dataset, encoder_name)

print("\n" + "=" * 65)
print("ALL 12 CONFIGURATIONS COMPLETED")
print("=" * 65)
