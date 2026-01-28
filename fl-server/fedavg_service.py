"""
FL Server - Federated Averaging (FedAvg) Service

Phase 4: Server-Side Aggregation

This module implements the complete FedAvg algorithm:
1. Collect weight updates from multiple Socket.io clients
2. Perform weighted averaging of all client weights
3. Update the Global Model stored on the server
4. Broadcast the updated model back to all connected clients

Author: FL System
"""

import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import json

@dataclass
class ClientUpdate:
    """Represents a weight update from a client"""
    client_id: str
    weights: Dict
    accuracy: float
    samples_trained: int
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict:
        return {
            "client_id": self.client_id,
            "weights": self.weights,
            "accuracy": self.accuracy,
            "samples_trained": self.samples_trained,
            "timestamp": self.timestamp.isoformat()
        }

@dataclass
class AggregationResult:
    """Result of FedAvg aggregation"""
    success: bool
    new_model_version: int
    aggregated_weights: Dict
    participating_clients: int
    average_accuracy: float
    total_samples: int
    message: str
    aggregation_time: float = 0.0

class FedAvgService:
    """
    Federated Averaging Service
    
    Implements the FedAvg algorithm for aggregating model updates
    from multiple clients in a privacy-preserving manner.
    """
    
    def __init__(self, min_clients: int = 3, max_clients: int = 10):
        """
        Initialize the FedAvg service.
        
        Args:
            min_clients: Minimum number of clients required to start aggregation
            max_clients: Maximum number of clients to include per round
        """
        self.min_clients = min_clients
        self.max_clients = max_clients
        self.pending_updates: List[ClientUpdate] = []
        self.current_round = 0
        self.global_model_version = 0
        self.global_model: Optional[Dict] = None
        self.round_history: List[Dict] = []
        
        print(f"FedAvg Service initialized")
        print(f"  - Min clients per round: {min_clients}")
        print(f"  - Max clients per round: {max_clients}")
    
    def add_update(self, update: ClientUpdate) -> Dict:
        """
        Add a client weight update to the pending queue.
        
        Args:
            update: ClientUpdate object containing weight update
            
        Returns:
            Dict with status and information about current aggregation state
        """
        self.pending_updates.append(update)
        
        status = {
            "status": "update_received",
            "client_id": update.client_id,
            "pending_count": len(self.pending_updates),
            "min_required": self.min_clients,
            "message": f"Weight update received from {update.client_id}"
        }
        
        # Check if we have enough clients to start aggregation
        if len(self.pending_updates) >= self.min_clients:
            status["ready_to_aggregate"] = True
            status["message"] = f"Ready to aggregate {len(self.pending_updates)} client updates"
        else:
            remaining = self.min_clients - len(self.pending_updates)
            status["ready_to_aggregate"] = False
            status["remaining_clients_needed"] = remaining
        
        return status
    
    def can_aggregate(self) -> bool:
        """Check if we have enough clients to perform aggregation"""
        return len(self.pending_updates) >= self.min_clients
    
    def get_pending_count(self) -> int:
        """Get the number of pending updates"""
        return len(self.pending_updates)
    
    def clear_pending_updates(self):
        """Clear all pending updates"""
        self.pending_updates = []
    
    def perform_federated_averaging(self) -> AggregationResult:
        """
        Perform Federated Averaging (FedAvg) on collected weight updates.
        
        The FedAvg algorithm:
        1. Calculate weight for each client based on samples_trained
        2. Weighted average of all client weights
        3. Update global model
        4. Broadcast new model to all clients
        
        Returns:
            AggregationResult with details of the aggregation
        """
        import time
        start_time = time.time()
        
        updates = self.pending_updates.copy()
        num_clients = len(updates)
        
        if num_clients < self.min_clients:
            return AggregationResult(
                success=False,
                new_model_version=self.global_model_version,
                aggregated_weights={},
                participating_clients=num_clients,
                average_accuracy=0.0,
                total_samples=0,
                message=f"Insufficient clients: {num_clients}/{self.min_clients}"
            )
        
        print("\n" + "="*60)
        print("FEDERATED AVERAGING (FedAvg)")
        print("="*60)
        print(f"Starting aggregation round with {num_clients} clients")
        
        # Calculate total samples for weighted averaging
        total_samples = sum(update.samples_trained for update in updates)
        
        if total_samples == 0:
            print("ERROR: No samples to aggregate")
            self.pending_updates = []
            return AggregationResult(
                success=False,
                new_model_version=self.global_model_version,
                aggregated_weights={},
                participating_clients=num_clients,
                average_accuracy=0.0,
                total_samples=0,
                message="No samples to aggregate"
            )
        
        print(f"Total samples: {total_samples}")
        print(f"Average samples per client: {total_samples/num_clients:.1f}")
        
        # Perform weighted averaging of weights
        aggregated_layers = []
        
        # Get reference layer names and shapes from first update
        first_update = updates[0]
        layer_names = [layer["name"] for layer in first_update.weights["layers"]]
        
        print(f"\nAggregating {len(layer_names)} layers:")
        
        for layer_idx, layer_name in enumerate(layer_names):
            # Get layer from first update for reference
            first_layer = first_update.weights["layers"][layer_idx]
            
            # Initialize accumulators
            weighted_weights = None
            weighted_biases = None
            
            print(f"  Layer {layer_idx+1}: {layer_name}")
            
            for update in updates:
                layer = update.weights["layers"][layer_idx]
                
                # Calculate client weight (proportional to samples trained)
                client_weight = update.samples_trained / total_samples
                
                # Convert to numpy arrays
                layer_weights = np.array(layer["weights"])
                layer_biases = np.array(layer["biases"])
                
                # Accumulate weighted sums
                if weighted_weights is None:
                    weighted_weights = layer_weights * client_weight
                    weighted_biases = layer_biases * client_weight
                else:
                    weighted_weights += layer_weights * client_weight
                    weighted_biases += layer_biases * client_weight
                
                print(f"    - {update.client_id}: weight={client_weight:.4f}, samples={update.samples_trained}")
            
            aggregated_layers.append({
                "name": layer_name,
                "weights": weighted_weights.tolist(),
                "biases": weighted_biases.tolist(),
                "activation": first_layer["activation"]
            })
            
            print(f"    → Aggregated shape: weights={weighted_weights.shape}, biases={weighted_biases.shape}")
        
        # Update global model version
        self.global_model_version += 1
        self.current_round = self.global_model_version
        
        # Calculate average accuracy
        avg_accuracy = sum(update.accuracy for update in updates) / num_clients
        
        # Get total parameters from first update
        total_params = first_update.weights["metadata"]["total_parameters"]
        
        # Create new global model
        self.global_model = {
            "version": self.global_model_version,
            "layers": aggregated_layers,
            "metadata": {
                "total_parameters": total_params,
                "created_at": datetime.now().isoformat(),
                "round": self.global_model_version,
                "aggregation_method": "fedavg",
                "participating_clients": num_clients,
                "total_samples_aggregated": total_samples,
                "average_client_accuracy": avg_accuracy,
                "aggregation_timestamp": datetime.now().isoformat()
            }
        }
        
        aggregation_time = time.time() - start_time
        
        # Record round history
        round_record = {
            "round": self.global_model_version,
            "num_clients": num_clients,
            "total_samples": total_samples,
            "average_accuracy": avg_accuracy,
            "aggregation_time": aggregation_time,
            "timestamp": datetime.now().isoformat(),
            "client_ids": [u.client_id for u in updates],
            "client_accuracies": [u.accuracy for u in updates],
            "client_samples": [u.samples_trained for u in updates]
        }
        self.round_history.append(round_record)
        
        print(f"\n{'='*60}")
        print(f"AGGREGATION COMPLETE")
        print(f"{'='*60}")
        print(f"New model version: {self.global_model_version}")
        print(f"Participating clients: {num_clients}")
        print(f"Total samples: {total_samples}")
        print(f"Average accuracy: {avg_accuracy:.4f}")
        print(f"Aggregation time: {aggregation_time:.3f}s")
        print(f"{'='*60}\n")
        
        # Clear pending updates
        self.pending_updates = []
        
        return AggregationResult(
            success=True,
            new_model_version=self.global_model_version,
            aggregated_weights=aggregated_layers,
            participating_clients=num_clients,
            average_accuracy=avg_accuracy,
            total_samples=total_samples,
            message=f"Successfully aggregated {num_clients} client updates",
            aggregation_time=aggregation_time
        )
    
    def get_global_model(self) -> Dict:
        """
        Get the current global model.
        
        Returns:
            Dict containing the global model weights and metadata
        """
        if self.global_model is None:
            return {
                "version": 0,
                "layers": [],
                "metadata": {
                    "total_parameters": 0,
                    "created_at": datetime.now().isoformat(),
                    "round": 0,
                    "message": "Initial model not yet created"
                }
            }
        
        return self.global_model
    
    def get_model_version(self) -> int:
        """Get the current global model version"""
        return self.global_model_version
    
    def get_statistics(self) -> Dict:
        """
        Get statistics about the federated learning process.
        
        Returns:
            Dict with various statistics
        """
        return {
            "current_round": self.current_round,
            "global_model_version": self.global_model_version,
            "pending_updates": len(self.pending_updates),
            "min_clients_required": self.min_clients,
            "total_rounds_completed": len(self.round_history),
            "round_history": self.round_history[-10:]  # Last 10 rounds
        }
    
    def get_client_info(self) -> List[Dict]:
        """
        Get information about all pending client updates.
        
        Returns:
            List of client update information
        """
        return [update.to_dict() for update in self.pending_updates]
    
    def reset(self):
        """Reset the FedAvg service to initial state"""
        self.pending_updates = []
        self.current_round = 0
        self.global_model_version = 0
        self.global_model = None
        self.round_history = []
        print("FedAvg Service reset to initial state")


def create_initial_model() -> Dict:
    """
    Create the initial global model for a new federated learning session.
    
    Returns:
        Dict containing initial model weights and metadata
    """
    print("Creating initial global model...")
    
    # Create a simple neural network structure matching TensorFlow.js client
    layers = [
        {
            "name": "dense_input",
            "weights": np.random.randn(128, 10).tolist(),
            "biases": np.random.randn(128).tolist(),
            "activation": "relu"
        },
        {
            "name": "dense_hidden_1",
            "weights": np.random.randn(64, 128).tolist(),
            "biases": np.random.randn(64).tolist(),
            "activation": "relu"
        },
        {
            "name": "dense_hidden_2",
            "weights": np.random.randn(32, 64).tolist(),
            "biases": np.random.randn(32).tolist(),
            "activation": "relu"
        },
        {
            "name": "dense_output",
            "weights": np.random.randn(2, 32).tolist(),
            "biases": np.random.randn(2).tolist(),
            "activation": "softmax"
        }
    ]
    
    # Calculate total parameters
    total_params = 0
    for layer in layers:
        total_params += np.array(layer["weights"]).size
        total_params += np.array(layer["biases"]).size
    
    model = {
        "version": 0,
        "layers": layers,
        "metadata": {
            "total_parameters": total_params,
            "created_at": datetime.now().isoformat(),
            "round": 0,
            "aggregation_method": "fedavg",
            "architecture": "dense_128_relu -> dense_64_relu -> dense_32_relu -> dense_2_softmax",
            "input_shape": [10],
            "output_classes": 2
        }
    }
    
    print(f"Initial model created with {total_params} parameters")
    return model


# Singleton instance
fedavg_service = FedAvgService(min_clients=3, max_clients=10)
initial_model = create_initial_model()

