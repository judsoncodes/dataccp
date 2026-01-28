/**
 * FL Client - TensorFlow.js Training Service
 * 
 * Phase 3: Client-Side Training with TensorFlow.js
 * 
 * This module provides a complete training pipeline:
 * 1. Fetches the 'Global Model' weights from the backend
 * 2. Loads the synthetic data from IndexedDB
 * 3. Performs 5 epochs of training locally on the device
 * 4. Extracts the new weights and prepares them for transmission
 */

import * as tf from '@tensorflow/tfjs';
import axios from 'axios';

// Training configuration
const TRAINING_CONFIG = {
  epochs: 5,
  batchSize: 16,
  validationSplit: 0.2,
  learningRate: 0.001,
  shuffle: true
};

// Global model URL
const SERVER_URL = process.env.REACT_APP_SERVER_URL || 'http://localhost:8000';

/**
 * Create a new sentiment analysis model for TensorFlow.js
 */
export const createSentimentModel = () => {
  console.log('Creating TensorFlow.js sentiment analysis model...');
  
  const model = tf.sequential({
    name: 'SentimentAnalysisModel'
  });
  
  // Input layer - 10 features
  model.add(tf.layers.dense({
    units: 128,
    activation: 'relu',
    inputShape: [10],
    kernelInitializer: 'glorotNormal',
    name: 'dense_input'
  }));
  
  // Dropout for regularization
  model.add(tf.layers.dropout({
    rate: 0.3,
    name: 'dropout_1'
  }));
  
  // Hidden layer 1
  model.add(tf.layers.dense({
    units: 64,
    activation: 'relu',
    kernelInitializer: 'glorotNormal',
    name: 'dense_hidden_1'
  }));
  
  // Dropout for regularization
  model.add(tf.layers.dropout({
    rate: 0.2,
    name: 'dropout_2'
  }));
  
  // Hidden layer 2
  model.add(tf.layers.dense({
    units: 32,
    activation: 'relu',
    kernelInitializer: 'glorotNormal',
    name: 'dense_hidden_2'
  }));
  
  // Output layer - 2 classes (negative, positive)
  model.add(tf.layers.dense({
    units: 2,
    activation: 'softmax',
    name: 'dense_output'
  }));
  
  // Compile model
  model.compile({
    optimizer: tf.train.adam(TRAINING_CONFIG.learningRate),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy', 'precision', 'recall']
  });
  
  console.log('Model created successfully');
  return model;
};

/**
 * Apply weights from global model to local model
 */
export const applyGlobalWeights = (localModel, globalWeights) => {
  if (!localModel || !globalWeights) {
    throw new Error('Model or weights not provided');
  }
  
  console.log('Applying global model weights...');
  
  try {
    const weights = [];
    
    globalWeights.layers.forEach(layer => {
      // Add weights tensor
      const weightsTensor = tf.tensor(layer.weights);
      weights.push(weightsTensor);
      
      // Add biases tensor if exists
      if (layer.biases && layer.biases.length > 0) {
        const biasesTensor = tf.tensor(layer.biases);
        weights.push(biasesTensor);
      }
    });
    
    localModel.setWeights(weights);
    
    console.log('Global weights applied successfully');
    return true;
  } catch (error) {
    console.error('Error applying global weights:', error);
    throw error;
  }
};

/**
 * Extract weights from local model for transmission
 */
export const extractLocalWeights = (localModel, modelVersion) => {
  if (!localModel) {
    throw new Error('Model not provided');
  }
  
  console.log('Extracting local model weights...');
  
  const weights = localModel.getWeights();
  const layers = [];
  
  // Group weights by layer (weights + biases)
  for (let i = 0; i < weights.length; i += 2) {
    const layerWeights = weights[i].arraySync();
    const layerBiases = weights[i + 1]?.arraySync() || [];
    
    // Get layer name from model architecture
    const layerIndex = Math.floor(i / 2);
    const layerConfig = localModel.layers[layerIndex]?.getConfig() || {};
    
    layers.push({
      name: layerConfig.name || `layer_${layerIndex}`,
      weights: layerWeights,
      biases: layerBiases,
      activation: layerConfig.activation || 'none'
    });
    
    // Clean up tensors
    weights[i].dispose();
    if (weights[i + 1]) {
      weights[i + 1].dispose();
    }
  }
  
  const extractedWeights = {
    layers: layers,
    metadata: {
      version: modelVersion,
      timestamp: new Date().toISOString(),
      architecture: 'dense_128_relu -> dense_64_relu -> dense_32_relu -> dense_2_softmax',
      inputShape: [10],
      outputClasses: 2,
      trainingConfig: TRAINING_CONFIG
    }
  };
  
  console.log(`Extracted weights from ${layers.length} layers`);
  return extractedWeights;
};

/**
 * Convert posts data to TensorFlow tensors
 */
export const prepareTrainingData = (posts) => {
  if (!posts || posts.length === 0) {
    throw new Error('No posts data provided');
  }
  
  console.log(`Preparing training data from ${posts.length} posts...`);
  
  // Extract features and labels
  const xs = posts.map(post => {
    if (post.features && post.features.length === 10) {
      return post.features;
    }
    // Generate features from text if not available
    return generateFeaturesFromText(post.text);
  });
  
  const ys = posts.map(post => {
    // One-hot encode: [negative, positive]
    return post.sentiment === 1 ? [0, 1] : [1, 0];
  });
  
  // Create tensors
  const xsTensor = tf.tensor2d(xs);
  const ysTensor = tf.tensor2d(ys);
  
  console.log(`Training tensors created: xs=${xsTensor.shape}, ys=${ysTensor.shape}`);
  
  return { xs: xsTensor, ys: ysTensor };
};

/**
 * Generate features from text (fallback if features not pre-computed)
 */
const generateFeaturesFromText = (text) => {
  const features = [];
  
  // Feature 1: Text length
  features.push(Math.min(text.length / 280, 10));
  
  // Feature 2: Emoji count
  const emojiRegex = /[\u{1F600}-\u{1F64F}\u{1F300}-\u{1F5FF}\u{1F680}-\u{1F6FF}\u{1F1E0}-\u{1F1FF}]/gu;
  features.push((text.match(emojiRegex) || []).length);
  
  // Feature 3: Exclamation marks
  features.push((text.match(/!/g) || []).length);
  
  // Feature 4: Word count
  features.push(Math.min(text.split(/\s+/).length / 50, 10));
  
  // Feature 5: Positive words
  const positiveWords = ['great', 'amazing', 'love', 'best', 'happy', 'good', 'awesome', 'excellent', 'wonderful', 'fantastic'];
  const posCount = positiveWords.reduce((count, word) => count + (text.toLowerCase().includes(word) ? 1 : 0), 0);
  features.push(posCount);
  
  // Feature 6: Negative words
  const negativeWords = ['terrible', 'awful', 'hate', 'worst', 'disappointed', 'bad', 'horrible', 'poor', 'frustrated', 'sad'];
  const negCount = negativeWords.reduce((count, word) => count + (text.toLowerCase().includes(word) ? 1 : 0), 0);
  features.push(negCount);
  
  // Feature 7: Question marks
  features.push((text.match(/\?/g) || []).length);
  
  // Feature 8: Hashtag count
  features.push((text.match(/#\w+/g) || []).length);
  
  // Feature 9: Mention count
  features.push((text.match(/@\w+/g) || []).length);
  
  // Feature 10: URL count
  features.push((text.match(/https?:\/\/\S+/g) || []).length);
  
  return features;
};

/**
 * Custom callback for training progress logging
 */
export const createTrainingCallbacks = (onEpochEnd, onTrainingEnd, logger) => {
  return {
    onEpochEnd: async (epoch, logs) => {
      const epochNum = epoch + 1;
      const message = `Epoch ${epochNum}/${TRAINING_CONFIG.epochs} - ` +
        `Loss: ${logs.loss.toFixed(4)}, ` +
        `Accuracy: ${(logs.acc * 100).toFixed(2)}%, ` +
        `Val Loss: ${logs.val_loss?.toFixed(4) || 'N/A'}, ` +
        `Val Acc: ${((logs.val_acc || 0) * 100).toFixed(2)}%`;
      
      logger(message);
      
      if (onEpochEnd) {
        await onEpochEnd(epochNum, logs);
      }
    },
    onTrainEnd: async (logs) => {
      const message = `Training completed - Final Loss: ${logs.loss.toFixed(4)}, Final Accuracy: ${(logs.acc * 100).toFixed(2)}%`;
      logger(message);
      
      if (onTrainingEnd) {
        await onTrainingEnd(logs);
      }
    }
  };
};

/**
 * Main training pipeline function
 * Implements all Phase 3 requirements:
 * 1. Fetch Global Model weights from backend
 * 2. Load synthetic data from IndexedDB
 * 3. Perform 5 epochs of training locally
 * 4. Extract new weights for transmission
 */
export const runTrainingPipeline = async (options) => {
  const {
    getPostsFromIndexedDB,
    fetchGlobalModel,
    onProgress,
    onEpochEnd,
    onComplete,
    onError
  } = options;
  
  const logger = (message) => {
    console.log(`[Training] ${message}`);
    if (onProgress) onProgress(message);
  };
  
  try {
    logger('='.repeat(60));
    logger('PHASE 3: Client-Side Training with TensorFlow.js');
    logger('='.repeat(60));
    
    // Step 1: Fetch Global Model weights from backend
    logger('\n📥 Step 1: Fetching Global Model weights from backend...');
    const globalModelResponse = await axios.get(`${SERVER_URL}/model/global`);
    const globalModel = globalModelResponse.data.model;
    const globalVersion = globalModelResponse.data.model_version;
    logger(`✅ Global model fetched (version: ${globalVersion})`);
    logger(`   Layers: ${globalModel.layers.length}`);
    logger(`   Parameters: ${globalModel.metadata?.total_parameters || 'N/A'}`);
    
    // Step 2: Load synthetic data from IndexedDB
    logger('\n📂 Step 2: Loading synthetic data from IndexedDB...');
    const posts = await getPostsFromIndexedDB();
    
    if (!posts || posts.length === 0) {
      throw new Error('No training data found in IndexedDB. Please generate synthetic data first.');
    }
    
    const positivePosts = posts.filter(p => p.sentiment === 1).length;
    const negativePosts = posts.filter(p => p.sentiment === 0).length;
    
    logger(`✅ Loaded ${posts.length} posts from IndexedDB`);
    logger(`   Positive: ${positivePosts} (${((positivePosts/posts.length)*100).toFixed(1)}%)`);
    logger(`   Negative: ${negativePosts} (${((negativePosts/posts.length)*100).toFixed(1)}%)`);
    
    // Step 3: Create and configure model
    logger('\n🧠 Step 3: Creating TensorFlow.js model...');
    const model = createSentimentModel();
    
    // Apply global weights if available
    if (globalModel) {
      applyGlobalWeights(model, globalModel);
      logger('✅ Global model weights applied to local model');
    }
    
    // Prepare training data
    logger('\n📊 Step 4: Preparing training tensors...');
    const { xs, ys } = prepareTrainingData(posts);
    
    // Split into train and validation sets
    const totalSize = xs.shape[0];
    const trainSize = Math.floor(totalSize * (1 - TRAINING_CONFIG.validationSplit));
    
    const xsTrain = xs.slice([0, 0], [trainSize, -1]);
    const ysTrain = ys.slice([0, 0], [trainSize, -1]);
    const xsVal = xs.slice([trainSize, 0], [-1, -1]);
    const ysVal = ys.slice([trainSize, 0], [-1, -1]);
    
    logger(`✅ Training set: ${xsTrain.shape[0]} samples`);
    logger(`   Validation set: ${xsVal.shape[0]} samples`);
    
    // Step 5: Perform 5 epochs of training locally
    logger(`\n🏋️ Step 5: Starting local training (${TRAINING_CONFIG.epochs} epochs)...`);
    logger(`   Batch size: ${TRAINING_CONFIG.batchSize}`);
    logger(`   Learning rate: ${TRAINING_CONFIG.learningRate}`);
    logger(`   Validation split: ${TRAINING_CONFIG.validationSplit * 100}%`);
    
    const trainingStartTime = Date.now();
    
    const history = await model.fit(xs, ys, {
      epochs: TRAINING_CONFIG.epochs,
      batchSize: TRAINING_CONFIG.batchSize,
      validationSplit: TRAINING_CONFIG.validationSplit,
      shuffle: TRAINING_CONFIG.shuffle,
      callbacks: createTrainingCallbacks(
        (epoch, logs) => onEpochEnd?.(epoch, logs),
        (logs) => {
          const trainingTime = ((Date.now() - trainingStartTime) / 1000).toFixed(2);
          logger(`\n⏱️ Training completed in ${trainingTime}s`);
          logger(`   Final training loss: ${logs.loss.toFixed(4)}`);
          logger(`   Final training accuracy: ${(logs.acc * 100).toFixed(2)}%`);
        },
        logger
      )
    });
    
    // Clean up tensors
    xs.dispose();
    ys.dispose();
    xsTrain.dispose();
    ysTrain.dispose();
    xsVal.dispose();
    ysVal.dispose();
    
    // Step 6: Extract new weights for transmission
    logger('\n📤 Step 6: Extracting trained weights for transmission...');
    const extractedWeights = extractLocalWeights(model, globalVersion + 1);
    
    logger('✅ Weight extraction complete');
    logger(`   New model version: ${extractedWeights.metadata.version}`);
    logger(`   Layers: ${extractedWeights.layers.length}`);
    
    // Get final metrics
    const finalMetrics = {
      accuracy: history.history.acc[history.history.acc.length - 1],
      loss: history.history.loss[history.history.loss.length - 1],
      valAccuracy: history.history.val_acc?.[history.history.val_acc.length - 1] || 0,
      valLoss: history.history.val_loss?.[history.history.loss.length - 1] || 0
    };
    
    logger('\n' + '='.repeat(60));
    logger('TRAINING PIPELINE COMPLETE');
    logger('='.repeat(60));
    logger(`Final Accuracy: ${(finalMetrics.accuracy * 100).toFixed(2)}%`);
    logger(`Final Loss: ${finalMetrics.loss.toFixed(4)}`);
    logger(`Validation Accuracy: ${(finalMetrics.valAccuracy * 100).toFixed(2)}%`);
    logger(`Weights ready for transmission to server`);
    logger('='.repeat(60));
    
    // Call completion callback
    if (onComplete) {
      await onComplete({
        weights: extractedWeights,
        history: history.history,
        metrics: finalMetrics
      });
    }
    
    return {
      weights: extractedWeights,
      history: history.history,
      metrics: finalMetrics,
      model: model
    };
    
  } catch (error) {
    logger(`\n❌ Training pipeline error: ${error.message}`);
    
    if (onError) {
      onError(error);
    }
    
    throw error;
  }
};

/**
 * Quick training function for simple use cases
 */
export const quickTrain = async (posts, globalWeights, onLog) => {
  const logger = onLog || ((msg) => console.log(`[QuickTrain] ${msg}`));
  
  try {
    // Create model
    const model = createSentimentModel();
    
    // Apply global weights if provided
    if (globalWeights) {
      applyGlobalWeights(model, globalWeights);
    }
    
    // Prepare data
    const { xs, ys } = prepareTrainingData(posts);
    
    // Train for 5 epochs
    logger('Starting quick training (5 epochs)...');
    const history = await model.fit(xs, ys, {
      epochs: 5,
      batchSize: 16,
      validationSplit: 0.2,
      callbacks: {
        onEpochEnd: (epoch, logs) => {
          logger(`Epoch ${epoch + 1}: Loss=${logs.loss.toFixed(4)}, Acc=${(logs.acc * 100).toFixed(2)}%`);
        }
      }
    });
    
    // Extract weights
    const weights = extractLocalWeights(model, 1);
    
    // Cleanup
    xs.dispose();
    ys.dispose();
    
    logger('Training complete!');
    
    return {
      weights,
      history: history.history,
      model
    };
    
  } catch (error) {
    logger(`Error: ${error.message}`);
    throw error;
  }
};

/**
 * Evaluate model on test data
 */
export const evaluateModel = async (model, posts) => {
  const { xs, ys } = prepareTrainingData(posts);
  
  const evaluation = model.evaluate(xs, ys, {
    batchSize: 16
  });
  
  const loss = await evaluation[0].data();
  const accuracy = await evaluation[1].data();
  
  xs.dispose();
  ys.dispose();
  
  return {
    loss: loss[0],
    accuracy: accuracy[0]
  };
};

export default {
  createSentimentModel,
  applyGlobalWeights,
  extractLocalWeights,
  prepareTrainingData,
  runTrainingPipeline,
  quickTrain,
  evaluateModel,
  TRAINING_CONFIG
};

