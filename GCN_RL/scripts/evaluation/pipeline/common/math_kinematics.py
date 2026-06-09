"""
math_and_kinematics.py
Utility functions for mathematical operations, normalization, and kinematic 
calculations (velocity, acceleration, and spatial distances) for trajectory data.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple


# ==========================================
# 1. Math and Normalization Utilities
# ==========================================

def normalize(values: np.ndarray) -> np.ndarray:
    """
    Applies min-max normalization to a given array, scaling values between 0 and 1.
    
    Args:
        values (np.ndarray): The input array to be normalized.
        
    Returns:
        np.ndarray: The normalized array. Returns an array of zeros if 
                    the maximum and minimum values are identical.
    """
    min_val = np.min(values)
    max_val = np.max(values)

    if max_val - min_val == 0:
        return np.zeros_like(values)
    
    return (values - min_val) / (max_val - min_val)


def normalize_two_columns(values_1: np.ndarray, values_2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Normalizes two arrays using a shared global minimum and maximum scale.
    This is crucial when two features must be compared on the same relative scale.
    
    Args:
        values_1 (np.ndarray): First input array.
        values_2 (np.ndarray): Second input array.
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: A tuple containing both normalized arrays.
    """
    combined_array = np.concatenate([values_1.flatten(), values_2.flatten()])
    min_val = np.min(combined_array)
    max_val = np.max(combined_array)

    if max_val - min_val == 0:
        return np.zeros_like(values_1), np.zeros_like(values_2)

    normalized_values_1 = (values_1 - min_val) / (max_val - min_val)
    normalized_values_2 = (values_2 - min_val) / (max_val - min_val)

    return normalized_values_1, normalized_values_2

def scale_to_minus1_1(x: pd.Series | np.ndarray) -> np.ndarray:
    """
    Linearly scale values to the [-1, 1] range.

    Parameters
    ----------
    x : pd.Series or np.ndarray
        Input values.

    Returns
    -------
    np.ndarray
        Scaled values.
    """
    x = np.asarray(x, dtype=float)
    x_min = np.nanmin(x)
    x_max = np.nanmax(x)

    if np.isclose(x_min, x_max):
        return np.zeros_like(x, dtype=float)

    return 2 * (x - x_min) / (x_max - x_min) - 1

def euclidean_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Compute row-wise Euclidean distance between two 2D position arrays.

    Parameters
    ----------
    a : np.ndarray
        Array of shape (T, 2).
    b : np.ndarray
        Array of shape (T, 2).

    Returns
    -------
    np.ndarray
        Row-wise distances with shape (T,).
    """
    return np.linalg.norm(a - b, axis=1)


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Computes the cosine similarity between two vectors.
    
    Args:
        vec1 (np.ndarray): First input vector.
        vec2 (np.ndarray): Second input vector.
        
    Returns:
        float: Cosine similarity value between [-1.0, 1.0]. 
               Returns 0.0 to avoid division by zero if either vector has a zero norm.
    """
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
        
    return float(np.dot(vec1, vec2) / (norm1 * norm2))


def get_min_nonzero_indices(probs: np.ndarray) -> np.ndarray:
    """
    Finds the indices of the minimum non-zero values along axis 1.
    Useful for identifying the closest targets ignoring zero distances.
    
    Args:
        probs (np.ndarray): A 2D array of numerical values.
        
    Returns:
        np.ndarray: A 1D array of indices representing the minimum non-zero values.
    """
    masked = np.where(probs == 0, np.inf, probs)
    return np.argmin(masked, axis=1)


def get_max_nonzero_indices(probs: np.ndarray) -> np.ndarray:
    """
    Finds the indices of the maximum non-zero values along axis 1.
    
    Args:
        probs (np.ndarray): A 2D array of numerical values (e.g., attention weights).
        
    Returns:
        np.ndarray: A 1D array of indices representing the maximum non-zero values.
    """
    masked = np.where(probs == 0, -np.inf, probs)
    return np.argmax(masked, axis=1)


# ==========================================
# 2. Kinematics and Spatial Calculations
# ==========================================

def acc_vel(coordinate: np.ndarray, time_step: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculates the scalar magnitudes of velocity and acceleration 
    given a sequence of 2D spatial coordinates.
    
    Args:
        coordinate (np.ndarray): Array of shape (T, 2) containing x, y coordinates.
        time_step (int, optional): The time interval between data points. Defaults to 1.
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: Arrays representing velocity and acceleration magnitudes.
    """
    x = coordinate[:, 0]
    y = coordinate[:, 1]
    
    # Calculate spatial differences
    delta_x = np.diff(x)
    delta_y = np.diff(y)
    
    # Velocity (scalar magnitude)
    velocity = np.sqrt((delta_x / time_step)**2 + (delta_y / time_step)**2)
    
    # Acceleration (scalar magnitude)
    delta_vx = np.diff(delta_x / time_step)
    delta_vy = np.diff(delta_y / time_step)
    acceleration = np.sqrt(delta_vx**2 + delta_vy**2) / time_step
    
    return velocity, acceleration


def cos_sim_agent_prey(agent: np.ndarray, prey: np.ndarray, timestep: int = 0) -> np.ndarray:
    """
    Calculates the time-lagged cosine similarity between the agent and prey trajectories.
    Converts agent_t and preys_t+n into aligned vectors for comparison.
    
    Args:
        agent (np.ndarray): Array of agent coordinates.
        prey (np.ndarray): Array of prey coordinates.
        timestep (int, optional): The time lag to apply. Defaults to 0.
        
    Returns:
        np.ndarray: Array of cosine similarities over time.
    """
    similarities = []
    for i in range(len(agent) - timestep):
        vec1 = np.array(agent[i + timestep])
        vec2 = np.array(prey[i])
        similarity = cosine_similarity(vec1, vec2)
        similarities.append(similarity)
        
    return np.array(similarities)


def dist_agent_prey(agent: np.ndarray, prey: np.ndarray, timestep: int = 0) -> np.ndarray:
    """
    Calculates the time-lagged Euclidean distance between the agent and prey.
    
    Args:
        agent (np.ndarray): Array of agent coordinates.
        prey (np.ndarray): Array of prey coordinates.
        timestep (int, optional): The time lag to apply. Defaults to 0.
        
    Returns:
        np.ndarray: Array of distances over time.
    """
    distances = []
    for i in range(len(agent) - timestep):
        vec1 = np.array(agent[i + timestep])
        vec2 = np.array(prey[i])
        distance = np.linalg.norm(vec2 - vec1)
        distances.append(distance)
        
    return np.array(distances)


def calculate_dist(agent_data: List[np.ndarray], index: int = -1, subject_type: str = "monkey") -> List[float]:
    """
    Calculates the distances from the agent to multiple preys at a specific timestep.
    
    Args:
        agent_data (List[np.ndarray]): A list where the 0th element is the agent array, 
                                       and subsequent elements are prey arrays.
        index (int, optional): The timestep index to evaluate. Defaults to -1 (last step).
        subject_type (str, optional): Type of subject ("human" expects 5 preys, "monkey" expects 2). 
                                      Defaults to "monkey".
        
    Returns:
        List[float]: A list of Euclidean distances to each prey.
    """
    agent = agent_data[0][index]
    
    if subject_type == "human":
        preys = [prey[index] for prey in agent_data[1:]]
    elif subject_type == "monkey":
        preys = [agent_data[1][index], agent_data[2][index]]
    else:
        raise ValueError("subject_type must be either 'human' or 'monkey'")
        
    distances = []
    for p in preys:
        dist = np.linalg.norm(agent - p)
        distances.append(float(dist))
        
    return distances


def reclassification_preys(agent: np.ndarray, prey1: np.ndarray, prey2: np.ndarray) -> Tuple[float, float]:
    """
    Calculates the final Euclidean distance between the agent and two preys 
    at the last available timestep.
    
    Args:
        agent (np.ndarray): Array of agent coordinates.
        prey1 (np.ndarray): Array of prey 1 coordinates.
        prey2 (np.ndarray): Array of prey 2 coordinates.
        
    Returns:
        Tuple[float, float]: Distance to prey 1 and distance to prey 2.
    """
    dist_end_agent_p1 = float(np.linalg.norm(agent[-1] - prey1[-1]))
    dist_end_agent_p2 = float(np.linalg.norm(agent[-1] - prey2[-1]))
    
    return dist_end_agent_p1, dist_end_agent_p2

