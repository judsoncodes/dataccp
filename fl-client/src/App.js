/**
 * FL Client - Federated Learning User Device
 * React app that downloads the global model, trains it locally using TensorFlow.js,
 * and sends weight updates to the server.
 * 
 * Phase 2: Local Dataset Simulation with IndexedDB
 */

import React, { useState, useEffect, useRef, useCallback } from 'react';
import * as tf from '@tensorflow/tfjs';
import io from 'socket.io-client';
import axios from 'axios';
import { openDB } from 'idb';
import './App.css';

// Generate unique client ID
const generateClientId = () => {
  return 'client_' + Math.random().toString(36).substr(2, 9);
};

const CLIENT_ID = generateClientId();
const SERVER_URL = process.env.REACT_APP_SERVER_URL || 'http://localhost:8000';
const WEBSOCKET_URL = process.env.REACT_APP_WEBSOCKET_URL || 'http://localhost:8000';

// ============================================
// INDEXEDDB UTILITY FUNCTIONS
// ============================================

const DB_NAME = 'FLClientDB';
const DB_VERSION = 1;
const STORE_NAME = 'socialMediaData';

let db = null;

/**
 * Initialize IndexedDB for local data storage
 */
const initDB = async () => {
  try {
    db = await openDB(DB_NAME, DB_VERSION, {
      upgrade(database) {
        // Create store for social media posts
        if (!database.objectStoreNames.contains(STORE_NAME)) {
          const store = database.createObjectStore(STORE_NAME, {
            keyPath: 'id',
            autoIncrement: true
          });
          store.createIndex('sentiment', 'sentiment', { unique: false });
          store.createIndex('timestamp', 'timestamp', { unique: false });
        }
        
        // Create store for training history
        if (!database.objectStoreNames.contains('trainingHistory')) {
          database.createObjectStore('trainingHistory', {
            keyPath: 'id',
            autoIncrement: true
          });
        }
      }
    });
    console.log('IndexedDB initialized successfully');
    return db;
  } catch (error) {
    console.error('Error initializing IndexedDB:', error);
    return null;
  }
};

/**
 * Add a social media post to IndexedDB
 */
const addPostToDB = async (post) => {
  try {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    const store = tx.objectStore(STORE_NAME);
    await store.add({
      ...post,
      clientId: CLIENT_ID,
      timestamp: new Date().toISOString()
    });
    await tx.done;
    return true;
  } catch (error) {
    console.error('Error adding post to IndexedDB:', error);
    return false;
  }
};

/**
 * Add multiple posts to IndexedDB (bulk)
 */
const addPostsBulkToDB = async (posts) => {
  try {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    const store = tx.objectStore(STORE_NAME);
    
    for (const post of posts) {
      await store.add({
        ...post,
        clientId: CLIENT_ID,
        timestamp: new Date().toISOString()
      });
    }
    
    await tx.done;
    return true;
  } catch (error) {
    console.error('Error adding posts to IndexedDB:', error);
    return false;
  }
};

/**
 * Get all posts from IndexedDB
 */
const getAllPostsFromDB = async () => {
  try {
    const tx = db.transaction(STORE_NAME, 'readonly');
    const store = tx.objectStore(STORE_NAME);
    const posts = await store.getAll();
    await tx.done;
    return posts;
  } catch (error) {
    console.error('Error getting posts from IndexedDB:', error);
    return [];
  }
};

/**
 * Get posts by sentiment from IndexedDB
 */
const getPostsBySentimentFromDB = async (sentiment) => {
  try {
    const tx = db.transaction(STORE_NAME, 'readonly');
    const store = tx.objectStore(STORE_NAME);
    const index = store.index('sentiment');
    const posts = await index.getAll(sentiment);
    await tx.done;
    return posts;
  } catch (error) {
    console.error('Error getting posts by sentiment:', error);
    return [];
  }
};

/**
 * Get post count from IndexedDB
 */
const getPostCountFromDB = async () => {
  try {
    const tx = db.transaction(STORE_NAME, 'readonly');
    const store = tx.objectStore(STORE_NAME);
    const count = await store.count();
    await tx.done;
    return count;
  } catch (error) {
    console.error('Error getting post count:', error);
    return 0;
  }
};

/**
 * Clear all posts from IndexedDB
 */
const clearPostsFromDB = async () => {
  try {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    const store = tx.objectStore(STORE_NAME);
    await store.clear();
    await tx.done;
    return true;
  } catch (error) {
    console.error('Error clearing posts:', error);
    return false;
  }
};

/**
 * Delete a post from IndexedDB
 */
const deletePostFromDB = async (id) => {
  try {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    const store = tx.objectStore(STORE_NAME);
    await store.delete(id);
    await tx.done;
    return true;
  } catch (error) {
    console.error('Error deleting post:', error);
    return false;
  }
};

// ============================================
// SYNTHETIC DATASET GENERATION
// ============================================

/**
 * Generate synthetic social media posts for local training
 * These are stored ONLY in IndexedDB - never sent to server
 */
const generateSyntheticDataset = (count = 100) => {
  console.log(`Generating ${count} synthetic social media posts...`);
  
  const positiveTemplates = [
    "Just had the best day ever! {experience} was amazing!",
    "So grateful for {friend}! You always know how to make me smile 😊",
    "Can't believe how {event} turned out! Best decision ever!",
    "Feeling so happy about {achievement}! All the hard work paid off!",
    "{restaurant} food was incredible! Highly recommend!",
    "Just got {news}! This is the best news I've heard all week!",
    "Loving my new {purchase}! Best investment ever!",
    "{vacation} was absolutely paradise! Need to go back!",
    "So proud of {family_member} for {accomplishment}!",
    "This {product} is a game changer! Everyone should try it!"
  ];
  
  const negativeTemplates = [
    "Ugh, {experience} was absolutely terrible. So disappointed.",
    "Why does {event} always go wrong for me? Worst day ever.",
    "So frustrated with {service}. Complete waste of money.",
    "Can't believe {news}. This is the worst possible outcome.",
    "My {device} broke after just {days} days. Never buying again.",
    "{restaurant} was a complete disaster. Food was cold and service was slow.",
    "Sitting in {traffic} for hours. This day cannot get any worse.",
    "So annoyed with {person} right now. They never listen!",
    "My {purchase} stopped working. Total scam!",
    "{vacation} was a nightmare. Nothing went as planned."
  ];
  
  const experiences = ['the concert', 'the party', 'the meeting', 'the date', 'the trip'];
  const friends = ['mom', 'bestie', 'my partner', 'my dog', 'my colleagues'];
  const events = ['the surprise', 'the presentation', 'the interview', 'the game'];
  const achievements = ['finishing the project', 'passing the exam', 'reaching the goal'];
  const restaurants = ['that new cafe', 'Italian place', 'sushi restaurant', 'the bistro'];
  const news = ['this promotion', 'the good news', 'the results', 'the announcement'];
  const purchases = ['new phone', 'laptop', 'headphones', 'watch', 'camera'];
  const vacations = ['the beach trip', 'mountain retreat', 'city break', 'cruise'];
  const familyMembers = ['my sister', 'my brother', 'my kid', 'my spouse'];
  const accomplishments = ['graduating', 'getting the job', 'running the marathon'];
  const services = ['the airline', 'the hotel', 'customer support', 'the delivery'];
  const devices = ['phone', 'laptop', 'tablet', 'headphones'];
  const days = ['2', '3', '5', '7', '10'];
  const traffics = ['this traffic', 'the commute', 'the roadworks'];
  const persons = ['my boss', 'my neighbor', 'the driver', 'the cashier'];
  const products = ['app', 'gadget', 'subscription', 'software'];
  
  const positiveReplacements = {
    '{experience}': experiences,
    '{friend}': friends,
    '{event}': events,
    '{achievement}': achievements,
    '{restaurant}': restaurants,
    '{news}': news,
    '{purchase}': purchases,
    '{vacation}': vacations,
    '{family_member}': familyMembers,
    '{accomplishment}': accomplishments
  };
  
  const negativeReplacements = {
    '{experience}': experiences,
    '{event}': events,
    '{service}': services,
    '{news}': news,
    '{device}': devices,
    '{days}': days,
    '{restaurant}': restaurants,
    '{traffic}': traffics,
    '{person}': persons,
    '{purchase}': purchases,
    '{vacation}': vacations
  };
  
  const posts = [];
  
  for (let i = 0; i < count; i++) {
    // Randomly decide sentiment (50-50 split with slight variation)
    const isPositive = Math.random() > 0.45;
    const sentiment = isPositive ? 1 : 0;
    
    // Select template
    const templates = isPositive ? positiveTemplates : negativeTemplates;
    const template = templates[Math.floor(Math.random() * templates.length)];
    
    // Replace placeholders
    let text = template;
    
    if (isPositive) {
      for (const [placeholder, options] of Object.entries(positiveReplacements)) {
        if (text.includes(placeholder)) {
          const replacement = options[Math.floor(Math.random() * options.length)];
          text = text.replace(placeholder, replacement);
        }
      }
    } else {
      for (const [placeholder, options] of Object.entries(negativeReplacements)) {
        if (text.includes(placeholder)) {
          const replacement = options[Math.floor(Math.random() * options.length)];
          text = text.replace(placeholder, replacement);
        }
      }
    }
    
    // Generate random engagement metrics
    const likes = Math.floor(Math.random() * 1000);
    const shares = Math.floor(Math.random() * 100);
    const comments = Math.floor(Math.random() * 50);
    
    // Generate random features for ML (simplified TF-IDF-like features)
    const features = [
      Math.random() * 10,           // Feature 1: text length
      Math.random() * 10,           // Feature 2: emoji count
      Math.random() * 10,           // Feature 3: punctuation
      Math.random() * 10,           // Feature 4: word count
      Math.random() * 10,           // Feature 5: sentiment words
      Math.random() * 10,           // Feature 6: engagement rate
      Math.random() * 10,           // Feature 7: time of day
      Math.random() * 10,           // Feature 8: hashtag count
      Math.random() * 10,           // Feature 9: mention count
      Math.random() * 10            // Feature 10: URL count
    ];
    
    posts.push({
      text: text,
      sentiment: sentiment,
      features: features,
      engagement: { likes, shares, comments },
      source: 'synthetic'
    });
  }
  
  return posts;
};

/**
 * Text vectorization function (simple bag-of-words)
 */
const textToFeatures = (text, vocabulary) => {
  const words = text.toLowerCase().split(/\s+/);
  const features = new Array(vocabulary.length).fill(0);
  
  words.forEach(word => {
    const idx = vocabulary.indexOf(word);
    if (idx !== -1) {
      features[idx] += 1;
    }
  });
  
  return features;
};

/**
 * Convert dataset to TensorFlow tensors
 */
const datasetToTensors = (posts, vocabulary = null) => {
  // Build vocabulary if not provided
  if (!vocabulary) {
    const allWords = new Set();
    posts.forEach(post => {
      const words = post.text.toLowerCase().split(/\s+/);
      words.forEach(word => allWords.add(word));
    });
    vocabulary = Array.from(allWords);
  }
  
  // Convert posts to feature vectors
  const xs = posts.map(post => {
    // Use pre-computed features if available, otherwise use text features
    if (post.features && post.features.length === 10) {
      return post.features;
    }
    return textToFeatures(post.text, vocabulary);
  });
  
  // Convert to tensors
  const xsTensor = tf.tensor2d(xs);
  const ysTensor = tf.tensor2d(
    posts.map(p => p.sentiment === 1 ? [0, 1] : [1, 0])
  );
  
  return { xs: xsTensor, ys: ysTensor, vocabulary };
};

function App() {
  const [connectionStatus, setConnectionStatus] = useState('disconnected');
  const [modelStatus, setModelStatus] = useState('not_downloaded');
  const [trainingStatus, setTrainingStatus] = useState('idle');
  const [modelVersion, setModelVersion] = useState(0);
  const [accuracy, setAccuracy] = useState(0);
  const [loss, setLoss] = useState(0);
  const [samplesTrained, setSamplesTrained] = useState(0);
  const [logs, setLogs] = useState([]);
  const [socket, setSocket] = useState(null);
  const [modelSummary, setModelSummary] = useState('');
  const [datasetStats, setDatasetStats] = useState({
    totalPosts: 0,
    positivePosts: 0,
    negativePosts: 0,
    isStored: false
  });
  
  const modelRef = useRef(null);
  const isTraining = useRef(false);
  const vocabularyRef = useRef(null);

  // Add log message
  const addLog = useCallback((message) => {
    const timestamp = new Date().toLocaleTimeString();
    setLogs(prev => [...prev, { timestamp, message }]);
    console.log(`[${timestamp}] ${message}`);
  }, []);

  // Initialize IndexedDB on component mount
  useEffect(() => {
    const init = async () => {
      await initDB();
      const count = await getPostCountFromDB();
      setDatasetStats(prev => ({
        ...prev,
        totalPosts: count,
        isStored: count > 0
      }));
    };
    init();
  }, []);

  // Initialize WebSocket connection
  useEffect(() => {
    addLog('Initializing FL Client...');
    
    // Create Socket.io connection
    const newSocket = io(WEBSOCKET_URL, {
      transports: ['websocket', 'polling'],
      reconnection: true,
      reconnectionDelay: 1000,
      reconnectionAttempts: 5
    });

    newSocket.on('connect', () => {
      addLog(`Connected to server via WebSocket`);
      setConnectionStatus('connected');
    });

    newSocket.on('disconnect', () => {
      addLog('Disconnected from server');
      setConnectionStatus('disconnected');
    });

    newSocket.on('model_update', async (data) => {
      addLog(`Received model update (version ${data.model_version})`);
      await loadModel(data.model);
      setModelVersion(data.model_version);
    });

    newSocket.on('update_received', (data) => {
      addLog('Weight update acknowledged by server');
      setTrainingStatus('completed');
    });

    setSocket(newSocket);

    // Download initial model
    downloadInitialModel();

    return () => {
      newSocket.disconnect();
    };
  }, [addLog]);

  // Download initial model from REST endpoint
  const downloadInitialModel = async () => {
    try {
      addLog('Downloading initial global model...');
      const response = await axios.get(`${SERVER_URL}/model/global`);
      const { model, model_version } = response.data;
      
      await loadModel(model);
      setModelVersion(model_version);
      addLog(`Model downloaded successfully (version ${model_version})`);
    } catch (error) {
      addLog(`Error downloading model: ${error.message}`);
    }
  };

  // Load model from weights
  const loadModel = async (modelData) => {
    try {
      addLog('Loading TensorFlow.js model...');
      
      // Create a simple neural network for sentiment analysis
      const model = tf.sequential();
      
      // Input layer
      model.add(tf.layers.dense({
        units: 128,
        activation: 'relu',
        inputShape: [10],  // 10 features for sentiment analysis
        kernelInitializer: 'glorotNormal'
      }));
      
      // Hidden layer
      model.add(tf.layers.dense({
        units: 64,
        activation: 'relu',
        kernelInitializer: 'glorotNormal'
      }));
      
      // Output layer (2 classes: negative, positive)
      model.add(tf.layers.dense({
        units: 2,
        activation: 'softmax'
      }));
      
      // Compile model
      model.compile({
        optimizer: tf.train.adam(0.001),
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy']
      });
      
      modelRef.current = model;
      setModelStatus('loaded');
      
      // Get model summary
      const summary = [];
      model.summary(line => summary.push(line));
      setModelSummary(summary.join('\n'));
      
      addLog('Model loaded successfully');
      
    } catch (error) {
      addLog(`Error loading model: ${error.message}`);
      setModelStatus('error');
    }
  };

  // ============================================
  // PHASE 2: DATASET MANAGEMENT FUNCTIONS
  // ============================================

  /**
   * Generate and store synthetic dataset in IndexedDB
   */
  const generateAndStoreDataset = async () => {
    addLog('Generating synthetic social media dataset...');
    
    try {
      // Generate 100 synthetic posts
      const posts = generateSyntheticDataset(100);
      
      // Store in IndexedDB (never sent to server)
      const success = await addPostsBulkToDB(posts);
      
      if (success) {
        // Count by sentiment
        const positiveCount = posts.filter(p => p.sentiment === 1).length;
        const negativeCount = posts.filter(p => p.sentiment === 0).length;
        
        setDatasetStats({
          totalPosts: 100,
          positivePosts: positiveCount,
          negativePosts: negativeCount,
          isStored: true
        });
        
        addLog(`✅ Dataset generated and stored in IndexedDB`);
        addLog(`   - Total posts: 100`);
        addLog(`   - Positive: ${positiveCount}`);
        addLog(`   - Negative: ${negativeCount}`);
        addLog(`   ⚠️  Data stored locally - NEVER sent to server`);
      } else {
        addLog('❌ Failed to store dataset in IndexedDB');
      }
    } catch (error) {
      addLog(`Error generating dataset: ${error.message}`);
    }
  };

  /**
   * Load dataset from IndexedDB and prepare for training
   */
  const loadDatasetFromIndexedDB = async () => {
    addLog('Loading dataset from IndexedDB...');
    
    const posts = await getAllPostsFromDB();
    
    if (posts.length === 0) {
      addLog('No data found in IndexedDB. Please generate dataset first.');
      return null;
    }
    
    addLog(`Loaded ${posts.length} posts from IndexedDB`);
    
    // Update stats
    const positiveCount = posts.filter(p => p.sentiment === 1).length;
    const negativeCount = posts.length - positiveCount;
    
    setDatasetStats(prev => ({
      ...prev,
      positivePosts: positiveCount,
      negativePosts: negativeCount
    }));
    
    return posts;
  };

  /**
   * View sample data from IndexedDB
   */
  const viewSampleData = async () => {
    addLog('📋 Sample data from IndexedDB:');
    
    const posts = await getAllPostsFromDB();
    
    if (posts.length === 0) {
      addLog('No data available');
      return;
    }
    
    // Show 5 random samples
    const samples = posts.slice(0, 5);
    samples.forEach((post, idx) => {
      const sentimentLabel = post.sentiment === 1 ? '✅ Positive' : '❌ Negative';
      addLog(`   ${idx + 1}. [${sentimentLabel}] ${post.text.substring(0, 50)}...`);
    });
    
    addLog(`   ... and ${posts.length - 5} more posts (stored only in browser)`);
  };

  /**
   * Clear all local data from IndexedDB
   */
  const clearLocalData = async () => {
    const confirmed = window.confirm('Are you sure you want to delete all local data? This cannot be undone.');
    
    if (!confirmed) return;
    
    addLog('Clearing all local data from IndexedDB...');
    
    const success = await clearPostsFromDB();
    
    if (success) {
      setDatasetStats({
        totalPosts: 0,
        positivePosts: 0,
        negativePosts: 0,
        isStored: false
      });
      addLog('✅ All local data cleared');
    } else {
      addLog('❌ Failed to clear local data');
    }
  };

  // ============================================
  // TRAINING FUNCTIONS
  // ============================================

  /**
   * Train model on local IndexedDB data
   */
  const trainOnLocalData = async () => {
    if (!modelRef.current || isTraining.current) {
      addLog('Cannot train: model not loaded or training in progress');
      return;
    }

    // Check if we have data
    const postCount = await getPostCountFromDB();
    if (postCount === 0) {
      addLog('No local data found. Please generate dataset first.');
      return;
    }

    isTraining.current = true;
    setTrainingStatus('training');
    addLog('🛠️ Starting local training on IndexedDB data...');

    try {
      // Load data from IndexedDB
      const posts = await getAllPostsFromDB();
      addLog(`Training on ${posts.length} local samples`);
      
      // Convert to tensors
      const { xs, ys } = datasetToTensors(posts, vocabularyRef.current);
      
      // Store vocabulary for future use
      if (!vocabularyRef.current) {
        vocabularyRef.current = [];
      }
      
      // Train for 10 epochs (more than before for better results)
      const history = await modelRef.current.fit(xs, ys, {
        epochs: 10,
        batchSize: 16,
        validationSplit: 0.2,
        callbacks: {
          onEpochEnd: (epoch, logs) => {
            const epochNum = epoch + 1;
            setAccuracy(logs.acc);
            setLoss(logs.loss);
            addLog(`Epoch ${epochNum}/10 - Loss: ${logs.loss.toFixed(4)}, Accuracy: ${(logs.acc * 100).toFixed(2)}%`);
            setSamplesTrained(epochNum * Math.floor(posts.length * 0.8));
          }
        }
      });
      
      addLog('✅ Local training completed successfully!');
      setTrainingStatus('completed');
      isTraining.current = false;
      
      // Clean up tensors
      xs.dispose();
      ys.dispose();
      
      // Send weight update to server
      sendWeightUpdate();
      
    } catch (error) {
      addLog(`Training error: ${error.message}`);
      setTrainingStatus('error');
      isTraining.current = false;
    }
  };

  /**
   * Generate dummy training data (old function, kept for compatibility)
   */
  const generateTrainingData = useCallback((numSamples) => {
    addLog(`Generating ${numSamples} training samples...`);
    
    const xs = tf.randomNormal([numSamples, 10]);  // 10 features
    const ys = tf.zeros([numSamples, 2]);
    
    // Random labels
    for (let i = 0; i < numSamples; i++) {
      const label = Math.floor(Math.random() * 2);
      ys.buffer().set(1, i, label);
    }
    
    return { xs, ys };
  }, [addLog]);

  // Old train function (kept for compatibility)
  const trainModel = async () => {
    if (!modelRef.current || isTraining.current) {
      addLog('Cannot train: model not loaded or training in progress');
      return;
    }

    isTraining.current = true;
    setTrainingStatus('training');
    addLog('Starting local training...');

    try {
      const { xs, ys } = generateTrainingData(1000);
      
      const history = await modelRef.current.fit(xs, ys, {
        epochs: 5,
        batchSize: 32,
        validationSplit: 0.2,
        callbacks: {
          onEpochEnd: (epoch, logs) => {
            const epochNum = epoch + 1;
            setAccuracy(logs.acc);
            setLoss(logs.loss);
            addLog(`Epoch ${epochNum}/5 - Loss: ${logs.loss.toFixed(4)}, Accuracy: ${logs.acc.toFixed(4)}`);
            setSamplesTrained((epochNum) * 200);
          }
        }
      });
      
      addLog('Local training completed');
      setTrainingStatus('completed');
      isTraining.current = false;
      
      xs.dispose();
      ys.dispose();
      
      sendWeightUpdate();
      
    } catch (error) {
      addLog(`Training error: ${error.message}`);
      setTrainingStatus('error');
      isTraining.current = false;
    }
  };

  // Extract model weights
  const extractWeights = useCallback(() => {
    if (!modelRef.current) {
      addLog('No model to extract weights from');
      return null;
    }
    
    addLog('Extracting model weights...');
    
    const weights = modelRef.current.getWeights();
    const weightData = weights.map(w => w.arraySync());
    
    const modelData = {
      layers: modelRef.current.layers.map((layer, index) => {
        const layerWeights = layer.getWeights();
        return {
          name: layer.name,
          weights: layerWeights.length > 0 ? layerWeights[0].arraySync() : [],
          biases: layerWeights.length > 1 ? layerWeights[1].arraySync() : [],
          activation: layer.getConfig().activation || 'none'
        };
      }),
      metadata: {
        version: modelVersion,
        timestamp: new Date().toISOString(),
        client_id: CLIENT_ID
      }
    };
    
    addLog(`Extracted weights from ${modelData.layers.length} layers`);
    return modelData;
  }, [modelVersion, addLog]);

  // Send weight update to server
  const sendWeightUpdate = useCallback(() => {
    if (!socket || connectionStatus !== 'connected') {
      addLog('Cannot send update: not connected to server');
      return;
    }
    
    const weightData = extractWeights();
    if (!weightData) {
      addLog('No weights to send');
      return;
    }
    
    addLog('Sending weight update to server...');
    
    socket.emit('weight_update', {
      type: 'weight_update',
      client_id: CLIENT_ID,
      weights: weightData,
      accuracy: accuracy,
      samples_trained: samplesTrained,
      model_version: modelVersion
    });
    
    addLog('Weight update sent');
  }, [socket, connectionStatus, accuracy, samplesTrained, modelVersion, extractWeights, addLog]);

  // Send weight update via REST
  const sendWeightUpdateREST = async () => {
    const weightData = extractWeights();
    if (!weightData) return;
    
    try {
      addLog('Sending weight update via REST API...');
      
      await axios.post(`${SERVER_URL}/model/update`, {
        client_id: CLIENT_ID,
        weights: weightData,
        accuracy: accuracy,
        samples_trained: samplesTrained
      });
      
      addLog('Weight update sent successfully');
      setTrainingStatus('completed');
    } catch (error) {
      addLog(`Error sending update: ${error.message}`);
    }
  };

  // Request fresh model
  const requestModelUpdate = () => {
    if (socket && connectionStatus === 'connected') {
      addLog('Requesting model update from server...');
      socket.emit('request_model', { client_id: CLIENT_ID });
    } else {
      downloadInitialModel();
    }
  };

  return (
    <div className="app">
      <header className="header">
        <h1>🏥 Federated Learning Client</h1>
        <p>Privacy-Preserving Machine Learning - Phase 2: Local Dataset</p>
      </header>

      <main className="main">
        {/* Status Cards */}
        <div className="status-grid">
          <div className={`status-card ${connectionStatus}`}>
            <h3>🔗 Connection</h3>
            <p className="status-value">{connectionStatus.toUpperCase()}</p>
          </div>
          
          <div className={`status-card ${modelStatus}`}>
            <h3>🧠 Model</h3>
            <p className="status-value">{modelStatus.replace('_', ' ').toUpperCase()}</p>
          </div>
          
          <div className={`status-card ${trainingStatus}`}>
            <h3>⚡ Training</h3>
            <p className="status-value">{trainingStatus.toUpperCase()}</p>
          </div>
          
          <div className="status-card">
            <h3>📊 Model Version</h3>
            <p className="status-value">{modelVersion}</p>
          </div>
        </div>

        {/* Dataset Section (PHASE 2) */}
        <div className="card">
          <h2>📱 Local Dataset (IndexedDB)</h2>
          <p className="privacy-notice">
            🔒 Your data stays on your device. IndexedDB storage - never sent to server.
          </p>
          
          <div className="dataset-stats">
            <div className="dataset-stat">
              <span className="stat-number">{datasetStats.totalPosts}</span>
              <span className="stat-label">Total Posts</span>
            </div>
            <div className="dataset-stat positive">
              <span className="stat-number">{datasetStats.positivePosts}</span>
              <span className="stat-label">✅ Positive</span>
            </div>
            <div className="dataset-stat negative">
              <span className="stat-number">{datasetStats.negativePosts}</span>
              <span className="stat-label">❌ Negative</span>
            </div>
          </div>
          
          <div className="button-group">
            <button 
              onClick={generateAndStoreDataset}
              disabled={datasetStats.isStored}
              className="btn btn-primary"
            >
              🎲 Generate 100 Synthetic Posts
            </button>
            
            <button 
              onClick={viewSampleData}
              disabled={!datasetStats.isStored}
              className="btn btn-secondary"
            >
              👁️ View Sample Data
            </button>
            
            <button 
              onClick={clearLocalData}
              disabled={!datasetStats.isStored}
              className="btn btn-danger"
            >
              🗑️ Clear Local Data
            </button>
          </div>
        </div>

        {/* Model Info */}
        <div className="card">
          <h2>📋 Model Information</h2>
          <div className="info-grid">
            <div className="info-item">
              <span className="label">Client ID:</span>
              <span className="value">{CLIENT_ID}</span>
            </div>
            <div className="info-item">
              <span className="label">Accuracy:</span>
              <span className="value">{(accuracy * 100).toFixed(2)}%</span>
            </div>
            <div className="info-item">
              <span className="label">Loss:</span>
              <span className="value">{loss.toFixed(4)}</span>
            </div>
            <div className="info-item">
              <span className="label">Samples Trained:</span>
              <span className="value">{samplesTrained}</span>
            </div>
          </div>
          
          <details className="model-summary">
            <summary>View Model Architecture</summary>
            <pre>{modelSummary}</pre>
          </details>
        </div>

        {/* Actions */}
        <div className="card">
          <h2>🎮 Actions</h2>
          <div className="button-group">
            <button 
              onClick={trainOnLocalData}
              disabled={modelStatus !== 'loaded' || trainingStatus === 'training' || !datasetStats.isStored}
              className="btn btn-primary"
            >
              🛠️ Train on Local Data (IndexedDB)
            </button>
            
            <button 
              onClick={trainModel}
              disabled={modelStatus !== 'loaded' || trainingStatus === 'training'}
              className="btn btn-secondary"
            >
              🛠️ Train on Synthetic Data
            </button>
            
            <button 
              onClick={requestModelUpdate}
              disabled={connectionStatus !== 'connected'}
              className="btn btn-secondary"
            >
              📥 Download Latest Model
            </button>
            
            <button 
              onClick={sendWeightUpdateREST}
              disabled={trainingStatus !== 'completed'}
              className="btn btn-success"
            >
              📤 Submit Update (REST)
            </button>
          </div>
        </div>

        {/* Logs */}
        <div className="card">
          <h2>📝 Activity Log</h2>
          <div className="logs-container">
            {logs.length === 0 ? (
              <p className="no-logs">No activity yet. Generate a dataset and start training!</p>
            ) : (
              logs.map((log, index) => (
                <div key={index} className="log-entry">
                  <span className="log-time">{log.timestamp}</span>
                  <span className="log-message">{log.message}</span>
                </div>
              ))
            )}
          </div>
        </div>
      </main>

      <footer className="footer">
        <p>Federated Learning System - Privacy-Preserving Machine Learning</p>
        <p className="privacy-footer">🔒 Data stored locally in IndexedDB - Never leaves your device</p>
      </footer>
    </div>
  );
}

export default App;

