"""
FL Server - Federated Learning Aggregator
FastAPI backend with Socket.io support for managing training rounds

Phase 4: Server-Side Aggregation (FedAvg)
- Collect weight updates from multiple Socket.io clients
- Perform Federated Averaging (FedAvg) algorithm
- Update and broadcast the Global Model to all clients
"""

import asyncio
import json
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from python_socketio import AsyncServer, AsyncASyncApp
import uvicorn

# Import FedAvg service
from fedavg_service import (
    FedAvgService,
    ClientUpdate,
    AggregationResult,
    create_initial_model,
    fedavg_service
)

# Initialize FastAPI app
app = FastAPI(
    title="FL Server - Federated Learning Aggregator",
    description="Backend for federated learning model aggregation",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Socket.io server
sio = AsyncServer(async_mode='asgi')
sio_app = AsyncASyncApp(sio)

# Store connected clients
connected_clients: Dict[str, WebSocket] = {}

# Global model version
global_model_version = 0

# Dummy initial model weights (simulating neural network weights)
def get_initial_model_weights():
    """Returns dummy initial model weights representing a neural network"""
    return {
        "version": global_model_version,
        "layers": [
            {
                "name": "dense_1",
                "weights": np.random.randn(128, 784).tolist(),
                "biases": np.random.randn(128).tolist(),
                "activation": "relu"
            },
            {
                "name": "dense_2",
                "weights": np.random.randn(64, 128).tolist(),
                "biases": np.random.randn(64).tolist(),
                "activation": "relu"
            },
            {
                "name": "output",
                "weights": np.random.randn(10, 64).tolist(),
                "biases": np.random.randn(10).tolist(),
                "activation": "softmax"
            }
        ],
        "metadata": {
            "total_parameters": 128*784 + 128 + 64*128 + 64 + 10*64 + 10,
            "created_at": "2024-01-01T00:00:00Z",
            "round": 0
        }
    }

# Global model state
global_model = get_initial_model_weights()

# Pydantic models for API
class WeightUpdate(BaseModel):
    client_id: str
    weights: dict
    accuracy: float
    samples_trained: int

class AggregationResult(BaseModel):
    new_model_version: int
    aggregated_weights: dict
    participating_clients: int
    average_accuracy: float

# Initialize global model using FedAvg service
global_model = create_initial_model()
fedavg_service.global_model = global_model

# WebSocket connection manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket, client_id: str):
        await websocket.accept()
        self.active_connections.append(websocket)
        connected_clients[client_id] = websocket
        print(f"Client {client_id} connected. Total connections: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket, client_id: str):
        self.active_connections.remove(websocket)
        if client_id in connected_clients:
            del connected_clients[client_id]
        print(f"Client {client_id} disconnected. Total connections: {len(self.active_connections)}")

    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            await connection.send_json(message)

manager = ConnectionManager()

# REST Endpoints

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "name": "FL Server - Federated Learning Aggregator",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "GET /model/global": "Get current global model weights",
            "POST /model/update": "Submit weight update from client",
            "GET /health": "Server health check",
            "WS /ws/{client_id}": "WebSocket connection"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "connected_clients": len(connected_clients),
        "model_version": global_model_version
    }

@app.get("/model/global")
async def get_global_model():
    """
    Returns the current global model weights.
    This is called by clients to download the model for local training.
    """
    global global_model, global_model_version
    
    return {
        "model": global_model,
        "model_version": global_model_version,
        "client_count": len(connected_clients)
    }

@app.post("/model/update")
async def submit_weight_update(update: WeightUpdate):
    """
    Receives weight updates from clients and performs Federated Averaging.
    
    Phase 4: Server-Side Aggregation
    - Add update to pending queue
    - Trigger aggregation when minimum clients (3) are reached
    - Broadcast updated model to all clients
    """
    global global_model, global_model_version
    
    print(f"\n📥 Received weight update from client {update.client_id}")
    print(f"   - Accuracy: {update.accuracy:.4f}")
    print(f"   - Samples trained: {update.samples_trained}")
    
    # Create ClientUpdate and add to FedAvg service
    client_update = ClientUpdate(
        client_id=update.client_id,
        weights=update.weights,
        accuracy=update.accuracy,
        samples_trained=update.samples_trained
    )
    
    # Add update to FedAvg service
    status = fedavg_service.add_update(client_update)
    
    # Check if we can perform aggregation
    if fedavg_service.can_aggregate():
        print(f"\n🚀 Starting FedAvg aggregation with {fedavg_service.get_pending_count()} clients...")
        
        # Perform FedAvg
        result = fedavg_service.perform_federated_averaging()
        
        if result.success:
            # Update global model reference
            global_model = fedavg_service.get_global_model()
            global_model_version = result.new_model_version
            
            # Broadcast new model to all connected clients
            await broadcast_model_update()
            
            return {
                "status": "aggregation_complete",
                "client_id": update.client_id,
                "message": f"FedAvg completed with {result.participating_clients} clients",
                "new_model_version": result.new_model_version,
                "average_accuracy": result.average_accuracy,
                "aggregation_time": f"{result.aggregation_time:.3f}s"
            }
        else:
            return {
                "status": "aggregation_failed",
                "client_id": update.client_id,
                "message": result.message
            }
    
    remaining = fedavg_service.min_clients - fedavg_service.get_pending_count()
    
    return {
        "status": "update_received",
        "client_id": update.client_id,
        "message": status["message"],
        "current_round": fedavg_service.get_model_version(),
        "pending_updates": fedavg_service.get_pending_count(),
        "remaining_for_aggregation": remaining,
        "aggregation_ready": fedavg_service.can_aggregate()
    }




async def broadcast_model_update():
    """Broadcast the updated global model to all connected clients"""
    global global_model, global_model_version
    
    broadcast_message = {
        "type": "model_update",
        "model": global_model,
        "model_version": global_model_version,
        "aggregation_info": {
            "round": global_model_version,
            "method": "fedavg"
        }
    }
    
    # Broadcast via WebSocket
    await manager.broadcast(broadcast_message)
    
    # Also emit via Socket.io
    await sio.emit('model_update', broadcast_message)
    
    print(f"\n📡 Broadcasted model version {global_model_version} to all clients")




@app.get("/stats")
async def get_statistics():
    """Get server statistics"""
    return {
        "connected_clients": len(connected_clients),
        "global_model_version": global_model_version,
        "total_parameters": global_model["metadata"]["total_parameters"],
        "rounds_completed": global_model_version
    }

# WebSocket endpoint
@app.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    """WebSocket endpoint for real-time communication with clients"""
    await manager.connect(websocket, client_id)
    
    try:
        # Send initial model to the newly connected client
        await websocket.send_json({
            "type": "model_update",
            "model": global_model,
            "model_version": global_model_version
        })
        
        # Main loop - receive messages from client
        while True:
            data = await websocket.receive_json()
            
            if data["type"] == "weight_update":
                # Process weight update
                print(f"Received weight update from {client_id}")
                # In real implementation: aggregate weights here
                
                # Send acknowledgment
                await websocket.send_json({
                    "type": "update_received",
                    "client_id": client_id,
                    "status": "success"
                })
                
            elif data["type"] == "request_model":
                # Send current global model
                await websocket.send_json({
                    "type": "model_update",
                    "model": global_model,
                    "model_version": global_model_version
                })
                
    except WebSocketDisconnect:
        manager.disconnect(websocket, client_id)

# Mount Socket.io app
app.mount("/socket.io", sio_app)

@sio.event
async def connect(sid, environ):
    print(f"Socket.io client connected: {sid}")

@sio.event
async def disconnect(sid):
    print(f"Socket.io client disconnected: {sid}")

@sio.event
async def weight_update(sid, data):
    """
    Handle weight update via Socket.io
    
    Phase 4: Server-Side Aggregation
    - Receive weight updates from Socket.io clients
    - Add to FedAvg service for aggregation
    - Trigger aggregation when minimum clients (3) reached
    - Broadcast updated model to all clients
    """
    global global_model, global_model_version
    
    print(f"\n📥 Socket.io: Received weight update from {sid}")
    
    try:
        client_id = data.get('client_id', sid)
        weights = data.get('weights', {})
        accuracy = data.get('accuracy', 0.0)
        samples_trained = data.get('samples_trained', 0)
        
        print(f"   - Client: {client_id}")
        print(f"   - Accuracy: {accuracy:.4f}")
        print(f"   - Samples: {samples_trained}")
        
        # Create ClientUpdate and add to FedAvg service
        client_update = ClientUpdate(
            client_id=client_id,
            weights=weights,
            accuracy=accuracy,
            samples_trained=samples_trained
        )
        
        # Add update to FedAvg service
        status = fedavg_service.add_update(client_update)
        
        # Check if we can perform aggregation
        if fedavg_service.can_aggregate():
            print(f"\n🚀 Socket.io: Starting FedAvg aggregation...")
            
            # Perform FedAvg
            result = fedavg_service.perform_federated_averaging()
            
            if result.success:
                # Update global model reference
                global_model = fedavg_service.get_global_model()
                global_model_version = result.new_model_version
                
                # Broadcast new model to all connected clients
                await broadcast_model_update()
                
                # Emit aggregation result
                await sio.emit('aggregation_complete', {
                    'status': 'success',
                    'new_model_version': result.new_model_version,
                    'participating_clients': result.participating_clients,
                    'average_accuracy': result.average_accuracy,
                    'aggregation_time': result.aggregation_time
                }, room=sid)
                
                print(f"   → Aggregation complete: v{result.new_model_version} with {result.participating_clients} clients")
            else:
                await sio.emit('aggregation_failed', {
                    'status': 'error',
                    'message': result.message
                }, room=sid)
        else:
            remaining = fedavg_service.min_clients - fedavg_service.get_pending_count()
            await sio.emit('update_received', {
                'status': 'pending',
                'client_id': client_id,
                'message': f"Update received. {remaining} more clients needed for aggregation",
                'pending_count': fedavg_service.get_pending_count()
            }, room=sid)
    
    except Exception as e:
        print(f"❌ Error processing weight update: {e}")
        await sio.emit('error', {'message': str(e)}, room=sid)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

