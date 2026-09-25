import numpy as np
import logging
import torch.nn.modules.loss as loss
from torch import Tensor
import torch
from CKA import CKA, CudaCKA
from typing import Union
from torch import nn
import lightning.pytorch as pl
from cca_zoo._base import _BaseModel
from cca_zoo.deep import DCCA, architectures
from cca_zoo.deep.data import NumpyDataset, check_dataset, get_dataloaders
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# instantiate logger
logger = logging.getLogger(__name__)
logger.propagate = True


# cca-zoo 2.6.0 calls BaseEstimator._get_tags(), which scikit-learn deprecated in 1.6 and removed in
# 1.7. DCCA.score() fits a linear MCCA on the latent representations, so without this the scoring
# step raises AttributeError on any environment newer than the scikit-learn 1.4.2 in requirements.
# Restoring the pre-1.6 behaviour: collect _more_tags() down the MRO.
if not hasattr(_BaseModel, "_get_tags"):
    def _get_tags(self):
        tags = {}
        for cls in reversed(type(self).__mro__):
            more_tags = getattr(cls, "_more_tags", None)
            if more_tags is not None:
                tags.update(more_tags(self))
        return tags

    _BaseModel._get_tags = _get_tags



def cartesian_to_hyperspherical(X):
    """
    Convert points in Cartesian coordinates to hyperspherical (n-sphere) coordinates in batch.
    Each row of the input X represents a point in Cartesian coordinates.
    The function returns a 2D array where each row represents the corresponding point in hyperspherical coordinates.
    For details see https://en.wikipedia.org/wiki/N-sphere#Spherical_coordinates
    """

    # Ensure X is a numpy array
    X = np.asarray(X)
    batch_size, dimensions = X.shape
    
    # Initialize the output array for hyperspherical coordinates
    hyperspherical_coords = np.zeros_like(X)
    
    # Compute the radial distances r for all points
    hyperspherical_coords[:, 0] = np.linalg.norm(X, axis=1)
    
    for i in range(1, dimensions - 1):
        # Compute the angles phi_1 to phi_{n-2} for all points
        hyperspherical_coords[:, i] = np.arctan2(np.linalg.norm(X[:, i:], axis=1), X[:, i - 1])
        
    # Compute the last angle phi_{n-1} for all points specifically
    hyperspherical_coords[:, -1] = np.arctan2(X[:, -1], X[:, -2])
    
    return hyperspherical_coords


def generate_correlated_random_space(n_samples, n_dimensions, random_state=None, standardize=False):
    """
    Generate a random space with correlated dimensions.

    Parameters:
    n_samples (int): Number of samples to generate.
    n_dimensions (int): Number of dimensions for the generated space. 
    random_state (int, optional): Random seed for reproducibility. Default is None.
    standardize (bool, optional): Whether to standardize the generated data. Default is False

    Returns:
    np.ndarray: A numpy array of shape (n_samples, n_dimensions) containing the generated samples.
    """
    # Set random seed for reproducibility if provided
    if random_state is not None:
        print(f"Setting random seed to: {random_state}")
        np.random.seed(random_state)

    # Step 1: Generate a random correlation matrix
    print(f"Generating random correlation matrix for {n_dimensions} dimensions...")
    random_matrix = np.random.uniform(-1, 1, (n_dimensions, n_dimensions))
    symmetric_matrix = (random_matrix + random_matrix.T) / 2
    np.fill_diagonal(symmetric_matrix, 1)
    
    # Step 2: Ensure the correlation matrix is positive definite
    while True:
        # Check eigenvalues
        eigenvals = np.linalg.eigvals(symmetric_matrix)
        min_eigenval = np.min(eigenvals)
        
        if min_eigenval > 0:
            break
        
        # If not positive definite, adjust the matrix
        # Add a small multiple of the identity matrix
        adjustment = (-min_eigenval + 0.01) * np.eye(n_dimensions)
        symmetric_matrix += adjustment
        
        # Rescale to ensure diagonal is 1
        d = np.diag(symmetric_matrix)
        symmetric_matrix = symmetric_matrix / np.sqrt(np.outer(d, d))
    
    correlation_matrix = symmetric_matrix
    
    # Step 3: Generate random means and standard deviations
    if standardize:
        # random means and standard deviations but the same for all dimensions
        means = np.repeat(np.random.rand(1) * 10, n_dimensions)
        std_devs = np.repeat(np.random.rand(1) * 2, n_dimensions)
    else:
        means = np.random.rand(n_dimensions) * 10  # Random means between 0 and 10
        std_devs = np.random.rand(n_dimensions) * 2  # Random standard deviations between 0 and 2

    # Step 4: Create the covariance matrix using the correlation matrix
    covariance_matrix = np.outer(std_devs, std_devs) * correlation_matrix

    # Step 5: Generate random samples from the multivariate normal distribution
    print("Generating random samples...")
    data = np.random.multivariate_normal(means, covariance_matrix, size=n_samples)
    print(f"Generated {n_samples} samples successfully.")

    return data

def generate_noise(data, noise_percentage, random_state=None):
    """
    Generate random noise scaled to a specified percentage of the reference data's power.
    
    Parameters:
    data (np.ndarray): Reference data to scale noise against, The noise will be generated in the same shape as this data
    noise_percentage (float): Desired noise level as percentage of signal (0.1 = 10%)
    random_state (int): Random seed for reproducibility
    
    Returns:
    np.ndarray: Generated noise array of shape data.shape
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    # Calculate signal power for each dimension
    signal_power = np.var(data, axis=0)
    
    # Calculate noise standard deviation for each dimension
    noise_std = np.sqrt(signal_power) * noise_percentage
    
    # Generate scaled random noise for each dimension
    noise = np.random.normal(0, 1, data.shape) * noise_std[np.newaxis, :]
    return noise


def calculate_kernel_cka(space_a, space_b, sigma=None):
    """
    Calculate the kernel centered kernel alignment (CKA) similarity between two spaces.
    implementation adopted from https://github.com/jayroxis/CKA-similarity/tree/main
    
    Parameters:
    space_a (np.ndarray or torch.Tensor): First space to compare
    space_b (np.ndarray or torch.Tensor): Second space to compare
    sigma (float, optional): Kernel width for the Gaussian kernel. Default is None.
    
    Returns:
    float: CKA similarity between the two spaces
    """
    space_a = torch.tensor(space_a, dtype=torch.float32)
    space_b = torch.tensor(space_b, dtype=torch.float32)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cuda_cka = CudaCKA(device=device)
    cka_similarity = cuda_cka.kernel_CKA(space_a, space_b, sigma=sigma)

    return cka_similarity
    


def calculate_dcca(space_a: np.ndarray, 
                   space_b: np.ndarray, 
                   latent_dimensions: int=None, 
                   epochs: int=100, 
                   batch_size: int=1000,
                   layer_sizes: list=None):
    """
    Calculate the Deep Canonical Correlation Analysis (DCCA) similarity between two spaces.
    Implementation adopted from https://github.com/jameschapman19/cca_zoo/tree/v2.3.7
    
    
    Parameters:
    space_a (np.ndarray): First space to compare
    space_b (np.ndarray): Second space to compare
    latent_dimensions (int, optional): Number of latent dimensions to use for the CCA model. Default is
        None, which uses the size of the smaller space.
    epochs (int, optional): Number of epochs for training the CCA model. Default is 100.
    batch_size (int, optional): Batch size for training the CCA model. Default is 1000.
    layer_sizes (list, optional): Hidden layer sizes of each encoder. Default is None (cca_zoo default).
    
    Returns:
    float: CCA similarity between the two spaces
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if latent_dimensions is None:
        latent_dimensions = min(space_a.shape[1], space_b.shape[1])

    space_a_train, space_a_test, space_b_train, space_b_test = train_test_split(
        space_a, space_b, test_size=0.2, random_state=42
    )
    # Standardize only on the training set
    scaler_a = StandardScaler().fit(space_a_train)
    scaler_b = StandardScaler().fit(space_b_train)

    space_a_train = scaler_a.transform(space_a_train)
    space_a_test = scaler_a.transform(space_a_test)
    space_b_train = scaler_b.transform(space_b_train)
    space_b_test = scaler_b.transform(space_b_test)

    # CreTE PyTorch dataloaders
    train_dataset = NumpyDataset([space_a_train, space_b_train])
    train_loader = get_dataloaders(train_dataset, batch_size=batch_size)

    test_dataset = NumpyDataset([space_a_test, space_b_test])
    test_loader = get_dataloaders(test_dataset)

    encoder_1 = architectures.Encoder(latent_dimensions=latent_dimensions, feature_size=space_a.shape[1],
                                      layer_sizes=layer_sizes)
    encoder_2 = architectures.Encoder(latent_dimensions=latent_dimensions, feature_size=space_b.shape[1],
                                      layer_sizes=layer_sizes)

    # Initialize the DCCA model
    dcca_model = DCCA(latent_dimensions=latent_dimensions, encoders=[encoder_1, encoder_2])

    # Train the model
    trainer = pl.Trainer(
        max_epochs=epochs,
        enable_checkpointing=False,
        enable_model_summary=False,
        accelerator=device,
        enable_progress_bar=True,
        logger=False  # Disable logging since we don't need it
    )
    trainer.fit(dcca_model, train_loader)

    # Compute similarity score
    train_similarity_score = dcca_model.score(train_loader)
    test_similarity_score = dcca_model.score(test_loader)
    logger.info(f"DCCA train similarity score: {train_similarity_score}")
    logger.info(f"DCCA test similarity score: {test_similarity_score}")

    return test_similarity_score