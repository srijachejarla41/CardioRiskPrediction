
from pathlib import Path

import numpy as np
import pandas as pd

from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    Context,
    Message,
    MetricRecord,
    RecordDict,
)
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

TRAIN_FILE = ROOT_DIR / "datasets" / "processed" / "train.csv"
MODEL_DIR = ROOT_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLUMN = "target"

NUM_CLIENTS = 3
DEFAULT_ROUNDS = 5
DEFAULT_LEARNING_RATE = 0.01
DEFAULT_LOCAL_EPOCHS = 5


# --------------------------------------------------
# DATA PARTITIONING
# --------------------------------------------------

def load_client_data(client_id, num_clients):
    """
    Divide the processed training dataset into
    deterministic partitions for simulated clients.
    """

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_FILE}"
        )

    data = pd.read_csv(TRAIN_FILE)

    if TARGET_COLUMN not in data.columns:
        raise ValueError("Target column is missing.")

    X = data.drop(columns=[TARGET_COLUMN]).to_numpy(
        dtype=np.float64
    )

    y = data[TARGET_COLUMN].to_numpy(dtype=np.float64)

    if not np.isfinite(X).all():
        raise ValueError("Training features contain invalid values.")

    if not np.isfinite(y).all():
        raise ValueError("Training targets contain invalid values.")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Target must contain only 0 and 1.")

    # Shuffle consistently before dividing the data.
    rng = np.random.default_rng(seed=42)
    indices = rng.permutation(len(X))

    partitions = np.array_split(indices, num_clients)

    client_indices = partitions[client_id]

    X_client = X[client_indices]
    y_client = y[client_indices]

    if len(X_client) == 0:
        raise ValueError("Client received an empty partition.")

    return X_client, y_client


# --------------------------------------------------
# LOGISTIC REGRESSION TRAINING
# --------------------------------------------------

def train_local_model(
    X,
    y,
    weights,
    bias,
    learning_rate,
    local_epochs,
):
    """
    Perform local binary Logistic Regression training
    using gradient descent.
    """

    weights = weights.copy()
    bias = bias.copy()

    number_of_samples = len(X)

    for _ in range(local_epochs):

        linear_output = X @ weights.T + bias

        linear_output = np.clip(
            linear_output,
            -500,
            500,
        )

        probabilities = 1.0 / (
            1.0 + np.exp(-linear_output)
        )

        errors = probabilities.reshape(-1) - y

        weight_gradient = (
            errors @ X
        ).reshape(1, -1) / number_of_samples

        bias_gradient = np.array([
            errors.mean()
        ])

        # L2 regularization.
        weight_gradient += 0.001 * weights

        weights -= learning_rate * weight_gradient
        bias -= learning_rate * bias_gradient

    # Calculate local binary cross-entropy loss.
    final_output = X @ weights.T + bias

    final_output = np.clip(
        final_output,
        -500,
        500,
    )

    final_probabilities = 1.0 / (
        1.0 + np.exp(-final_output)
    )

    final_probabilities = np.clip(
        final_probabilities.reshape(-1),
        1e-10,
        1.0 - 1e-10,
    )

    loss = -np.mean(
        y * np.log(final_probabilities)
        + (1 - y) * np.log(1 - final_probabilities)
    )

    return weights, bias, float(loss)


# --------------------------------------------------
# FLOWER CLIENT APPLICATION
# --------------------------------------------------

client_app = ClientApp()


@client_app.train()
def train_client(msg: Message, context: Context):
    """
    Receive global parameters, train locally,
    and return updated parameters.
    """

    # Get global model parameters.
    arrays = msg.content["arrays"].to_numpy_ndarrays()

    weights = arrays[0]
    bias = arrays[1]

    # Read training configuration.
    config = msg.content["config"]

    learning_rate = float(
        config["learning-rate"]
    )

    local_epochs = int(
        config["local-epochs"]
    )

    num_clients = int(
        config["num-clients"]
    )

    # Assign a deterministic partition using the node ID.
    client_id = int(context.node_id) % num_clients

    print(f"\nClient {client_id} training started...")

    X_client, y_client = load_client_data(
        client_id,
        num_clients,
    )

    updated_weights, updated_bias, loss = train_local_model(
        X_client,
        y_client,
        weights,
        bias,
        learning_rate,
        local_epochs,
    )

    print(
        f"Client {client_id}: "
        f"samples={len(X_client)}, loss={loss:.4f}"
    )

    # Package updated parameters.
    updated_arrays = ArrayRecord([
        updated_weights,
        updated_bias,
    ])

    # Return the number of samples for weighted FedAvg.
    metrics = MetricRecord({
        "num-examples": int(len(X_client)),
        "train-loss": float(loss),
    })

    reply_content = RecordDict({
        "arrays": updated_arrays,
        "metrics": metrics,
    })

    return Message(
        content=reply_content,
        reply_to=msg,
    )


# --------------------------------------------------
# FLOWER SERVER APPLICATION
# --------------------------------------------------

server_app = ServerApp()


@server_app.main()
def server_main(grid: Grid, context: Context):
    """
    Initialize the global model and run FedAvg.
    """

    print("\n========== FEDERATED LEARNING ==========")

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_FILE}"
        )

    train_data = pd.read_csv(TRAIN_FILE)

    if TARGET_COLUMN not in train_data.columns:
        raise ValueError("Target column is missing.")

    feature_names = [
        column
        for column in train_data.columns
        if column != TARGET_COLUMN
    ]

    number_of_features = len(feature_names)

    num_rounds = int(
        context.run_config.get(
            "num-server-rounds",
            DEFAULT_ROUNDS,
        )
    )

    print(f"Number of clients: {NUM_CLIENTS}")
    print(f"Number of features: {number_of_features}")
    print(f"Communication rounds: {num_rounds}")

    # Initialize global Logistic Regression parameters.
    initial_weights = np.zeros(
        (1, number_of_features),
        dtype=np.float64,
    )

    initial_bias = np.zeros(
        (1,),
        dtype=np.float64,
    )

    initial_arrays = ArrayRecord([
        initial_weights,
        initial_bias,
    ])

    # Configure FedAvg.
    strategy = FedAvg(
        fraction_train=1.0,
        fraction_evaluate=0.0,
        min_train_nodes=NUM_CLIENTS,
        min_available_nodes=NUM_CLIENTS,
    )

    train_config = ConfigRecord({
        "learning-rate": DEFAULT_LEARNING_RATE,
        "local-epochs": DEFAULT_LOCAL_EPOCHS,
        "num-clients": NUM_CLIENTS,
    })

    print("\nStarting FedAvg training...")

    result = strategy.start(
        grid=grid,
        initial_arrays=initial_arrays,
        train_config=train_config,
        num_rounds=num_rounds,
    )

    # Extract final global parameters.
    final_arrays = result.arrays.to_numpy_ndarrays()

    final_weights = final_arrays[0]
    final_bias = final_arrays[1]

    # Save the final federated model parameters.
    output_file = MODEL_DIR / "federated_logistic_regression.npz"

    np.savez(
        output_file,
        weights=final_weights,
        bias=final_bias,
        feature_names=np.asarray(feature_names),
    )

    print("\nFederated learning completed!")
    print(f"Final model saved at: {output_file}")
    print("========================================")


# --------------------------------------------------
# EXPORT FLOWER APPLICATIONS
# --------------------------------------------------

client_app = client_app
server_app = server_app
