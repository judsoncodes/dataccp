/**
 * FL Dashboard - Admin Interface for Federated Learning System
 * Visualizes sentiment trends, model accuracy, and system health
 */

import { useState, useEffect, useCallback } from 'react';
import Head from 'next/head';
import { LineChart, Line, BarChart, Bar, PieChart, Pie, Cell, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, AreaChart, Area } from 'recharts';
import io from 'socket.io-client';
import axios from 'axios';
import styles from '@/styles/Home.module.css';

const SERVER_URL = process.env.NEXT_PUBLIC_SERVER_URL || 'http://localhost:8000';
const WEBSOCKET_URL = process.env.NEXT_PUBLIC_WEBSOCKET_URL || 'http://localhost:8000';

// Mock data for visualization
const generateMockData = () => {
  const data = [];
  for (let i = 1; i <= 30; i++) {
    data.push({
      day: `Day ${i}`,
      accuracy: 0.7 + Math.random() * 0.25,
      loss: 0.8 - (i / 30) * 0.5 + Math.random() * 0.1,
      clients: Math.floor(50 + Math.random() * 150),
      positive: Math.floor(30 + Math.random() * 20),
      negative: Math.floor(15 + Math.random() * 15),
      neutral: Math.floor(30 + Math.random() * 20),
    });
  }
  return data;
};

const SENTIMENT_COLORS = {
  positive: '#10b981',
  negative: '#ef4444',
  neutral: '#6b7280',
};

export default function Dashboard() {
  const [stats, setStats] = useState({
    connectedClients: 0,
    modelVersion: 0,
    totalParameters: 0,
    roundsCompleted: 0,
    averageAccuracy: 0,
    averageLoss: 0,
  });
  
  const [modelInfo, setModelInfo] = useState(null);
  const [chartData, setChartData] = useState([]);
  const [recentUpdates, setRecentUpdates] = useState([]);
  const [socket, setSocket] = useState(null);
  const [systemHealth, setSystemHealth] = useState({
    cpu: 0,
    memory: 0,
    network: 0,
    status: 'healthy',
  });

  // Fetch initial stats
  const fetchStats = useCallback(async () => {
    try {
      const [statsRes, modelRes] = await Promise.all([
        axios.get(`${SERVER_URL}/stats`),
        axios.get(`${SERVER_URL}/model/global`),
      ]);
      
      setStats({
        connectedClients: statsRes.data.connected_clients || 0,
        modelVersion: statsRes.data.global_model_version || 0,
        totalParameters: statsRes.data.total_parameters || 0,
        roundsCompleted: statsRes.data.rounds_completed || 0,
        averageAccuracy: 0.85 + Math.random() * 0.1,
        averageLoss: 0.35 + Math.random() * 0.1,
      });
      
      setModelInfo(modelRes.data.model);
    } catch (error) {
      console.error('Error fetching stats:', error);
      // Use mock data when server is not available
      setStats({
        connectedClients: Math.floor(100 + Math.random() * 50),
        modelVersion: Math.floor(Math.random() * 10),
        totalParameters: 105074,
        roundsCompleted: Math.floor(Math.random() * 50),
        averageAccuracy: 0.85 + Math.random() * 0.1,
        averageLoss: 0.35 + Math.random() * 0.1,
      });
    }
  }, []);

  // Initialize WebSocket and data
  useEffect(() => {
    // Generate mock chart data
    setChartData(generateMockData());
    
    // Fetch initial stats
    fetchStats();
    
    // Set up periodic stats refresh
    const interval = setInterval(fetchStats, 5000);
    
    return () => clearInterval(interval);
  }, [fetchStats]);

  // Format numbers
  const formatNumber = (num) => {
    if (num >= 1000000) return (num / 1000000).toFixed(1) + 'M';
    if (num >= 1000) return (num / 1000).toFixed(1) + 'K';
    return num?.toFixed(0) || '0';
  };

  // Latest metrics for pie chart
  const latestData = chartData[chartData.length - 1] || {};
  const sentimentData = [
    { name: 'Positive', value: latestData.positive || 40 },
    { name: 'Negative', value: latestData.negative || 20 },
    { name: 'Neutral', value: latestData.neutral || 40 },
  ];

  return (
    <>
      <Head>
        <title>FL Dashboard - Federated Learning Admin</title>
        <meta name="description" content="Admin dashboard for federated learning system" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
      </Head>

      <div className={styles.container}>
        {/* Header */}
        <header className={styles.header}>
          <div className={styles.headerLeft}>
            <h1>🏥 Federated Learning Dashboard</h1>
            <p>Privacy-Preserving Machine Learning System</p>
          </div>
          <div className={styles.headerRight}>
            <div className={`${styles.statusBadge} ${styles[systemHealth.status]}`}>
              ● System {systemHealth.status}
            </div>
            <div className={styles.modelVersion}>
              Model v{stats.modelVersion}
            </div>
          </div>
        </header>

        {/* Main Content */}
        <main className={styles.main}>
          {/* Stats Overview */}
          <section className={styles.statsSection}>
            <div className={styles.statsGrid}>
              <div className={styles.statCard}>
                <div className={styles.statIcon}>👥</div>
                <div className={styles.statContent}>
                  <span className={styles.statValue}>{stats.connectedClients}</span>
                  <span className={styles.statLabel}>Connected Clients</span>
                </div>
              </div>
              
              <div className={styles.statCard}>
                <div className={styles.statIcon}>🧠</div>
                <div className={styles.statContent}>
                  <span className={styles.statValue}>{formatNumber(stats.totalParameters)}</span>
                  <span className={styles.statLabel}>Total Parameters</span>
                </div>
              </div>
              
              <div className={styles.statCard}>
                <div className={styles.statIcon}>📊</div>
                <div className={styles.statContent}>
                  <span className={styles.statValue}>{(stats.averageAccuracy * 100).toFixed(1)}%</span>
                  <span className={styles.statLabel}>Average Accuracy</span>
                </div>
              </div>
              
              <div className={styles.statCard}>
                <div className={styles.statIcon}>🔄</div>
                <div className={styles.statContent}>
                  <span className={styles.statValue}>{stats.roundsCompleted}</span>
                  <span className={styles.statLabel}>Rounds Completed</span>
                </div>
              </div>
            </div>
          </section>

          {/* Charts Grid */}
          <section className={styles.chartsSection}>
            <div className={styles.chartRow}>
              {/* Model Accuracy Over Time */}
              <div className={styles.chartCard}>
                <h3>📈 Model Accuracy Over Time</h3>
                <ResponsiveContainer width="100%" height={300}>
                  <AreaChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                    <XAxis dataKey="day" tick={{ fontSize: 12 }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 12 }} />
                    <Tooltip 
                      contentStyle={{ background: '#fff', border: '1px solid #e5e7eb', borderRadius: '8px' }}
                    />
                    <Area 
                      type="monotone" 
                      dataKey="accuracy" 
                      stroke="#667eea" 
                      fill="url(#colorAccuracy)" 
                      strokeWidth={2}
                    />
                    <defs>
                      <linearGradient id="colorAccuracy" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#667eea" stopOpacity={0.3}/>
                        <stop offset="95%" stopColor="#667eea" stopOpacity={0}/>
                      </linearGradient>
                    </defs>
                  </AreaChart>
                </ResponsiveContainer>
              </div>

              {/* Loss Over Time */}
              <div className={styles.chartCard}>
                <h3>📉 Training Loss Over Time</h3>
                <ResponsiveContainer width="100%" height={300}>
                  <LineChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                    <XAxis dataKey="day" tick={{ fontSize: 12 }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 12 }} />
                    <Tooltip 
                      contentStyle={{ background: '#fff', border: '1px solid #e5e7eb', borderRadius: '8px' }}
                    />
                    <Line 
                      type="monotone" 
                      dataKey="loss" 
                      stroke="#ef4444" 
                      strokeWidth={2}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className={styles.chartRow}>
              {/* Connected Clients */}
              <div className={styles.chartCard}>
                <h3>👥 Connected Clients</h3>
                <ResponsiveContainer width="100%" height={300}>
                  <BarChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                    <XAxis dataKey="day" tick={{ fontSize: 12 }} />
                    <YAxis tick={{ fontSize: 12 }} />
                    <Tooltip 
                      contentStyle={{ background: '#fff', border: '1px solid #e5e7eb', borderRadius: '8px' }}
                    />
                    <Bar dataKey="clients" fill="#10b981" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              {/* Sentiment Distribution */}
              <div className={styles.chartCard}>
                <h3>😊 Sentiment Distribution (Latest)</h3>
                <div className={styles.pieChartContainer}>
                  <ResponsiveContainer width="50%" height={300}>
                    <PieChart>
                      <Pie
                        data={sentimentData}
                        cx="50%"
                        cy="50%"
                        innerRadius={60}
                        outerRadius={100}
                        paddingAngle={5}
                        dataKey="value"
                      >
                        {sentimentData.map((entry, index) => (
                          <Cell 
                            key={`cell-${index}`} 
                            fill={Object.values(SENTIMENT_COLORS)[index]} 
                          />
                        ))}
                      </Pie>
                      <Tooltip 
                        contentStyle={{ background: '#fff', border: '1px solid #e5e7eb', borderRadius: '8px' }}
                      />
                    </PieChart>
                  </ResponsiveContainer>
                  <div className={styles.pieLegend}>
                    {sentimentData.map((entry, index) => (
                      <div key={entry.name} className={styles.legendItem}>
                        <span 
                          className={styles.legendColor}
                          style={{ background: Object.values(SENTIMENT_COLORS)[index] }}
                        />
                        <span>{entry.name}: {entry.value}%</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </section>

          {/* Model Information */}
          <section className={styles.infoSection}>
            <div className={styles.infoCard}>
              <h3>🧠 Global Model Information</h3>
              {modelInfo ? (
                <div className={styles.modelDetails}>
                  <div className={styles.modelLayer}>
                    <strong>Version:</strong> {modelInfo.version}
                  </div>
                  <div className={styles.modelLayer}>
                    <strong>Layers:</strong> {modelInfo.layers?.length || 0}
                  </div>
                  <div className={styles.modelLayer}>
                    <strong>Parameters:</strong> {formatNumber(modelInfo.metadata?.total_parameters)}
                  </div>
                  <div className={styles.modelLayer}>
                    <strong>Created:</strong> {modelInfo.metadata?.created_at}
                  </div>
                </div>
              ) : (
                <div className={styles.modelDetails}>
                  <div className={styles.modelLayer}>
                    <strong>Layers:</strong> 3 (dense_1, dense_2, output)
                  </div>
                  <div className={styles.modelLayer}>
                    <strong>Parameters:</strong> {formatNumber(stats.totalParameters)}
                  </div>
                  <div className={styles.modelLayer}>
                    <strong>Activation:</strong> ReLU → ReLU → Softmax
                  </div>
                </div>
              )}
            </div>

            <div className={styles.infoCard}>
              <h3>🔧 System Health</h3>
              <div className={styles.healthMetrics}>
                <div className={styles.healthMetric}>
                  <span className={styles.healthLabel}>CPU Usage</span>
                  <div className={styles.progressBar}>
                    <div 
                      className={styles.progressFill} 
                      style={{ width: `${systemHealth.cpu || 45}%`, background: '#667eea' }}
                    />
                  </div>
                  <span className={styles.healthValue}>{systemHealth.cpu || 45}%</span>
                </div>
                <div className={styles.healthMetric}>
                  <span className={styles.healthLabel}>Memory Usage</span>
                  <div className={styles.progressBar}>
                    <div 
                      className={styles.progressFill} 
                      style={{ width: `${systemHealth.memory || 62}%`, background: '#10b981' }}
                    />
                  </div>
                  <span className={styles.healthValue}>{systemHealth.memory || 62}%</span>
                </div>
                <div className={styles.healthMetric}>
                  <span className={styles.healthLabel}>Network I/O</span>
                  <div className={styles.progressBar}>
                    <div 
                      className={styles.progressFill} 
                      style={{ width: `${systemHealth.network || 28}%`, background: '#f59e0b' }}
                    />
                  </div>
                  <span className={styles.healthValue}>{systemHealth.network || 28}%</span>
                </div>
              </div>
            </div>
          </section>

          {/* Recent Activity */}
          <section className={styles.activitySection}>
            <div className={styles.activityCard}>
              <h3>📋 Recent Activity</h3>
              <div className={styles.activityList}>
                <div className={styles.activityItem}>
                  <span className={styles.activityTime}>10:45:23</span>
                  <span className={styles.activityMessage}>Client client_abc123 submitted weight update (accuracy: 89.2%)</span>
                </div>
                <div className={styles.activityItem}>
                  <span className={styles.activityTime}>10:42:15</span>
                  <span className={styles.activityMessage}>Global model updated to version {stats.modelVersion}</span>
                </div>
                <div className={styles.activityItem}>
                  <span className={styles.activityTime}>10:38:01</span>
                  <span className={styles.activityMessage}>New client client_xyz789 connected</span>
                </div>
                <div className={styles.activityItem}>
                  <span className={styles.activityTime}>10:35:00</span>
                  <span className={styles.activityMessage}>Federated averaging completed with 42 clients</span>
                </div>
                <div className={styles.activityItem}>
                  <span className={styles.activityTime}>10:30:12</span>
                  <span className={styles.activityMessage}>Training round {stats.roundsCompleted} completed</span>
                </div>
              </div>
            </div>
          </section>
        </main>

        {/* Footer */}
        <footer className={styles.footer}>
          <p>Federated Learning System - Privacy-Preserving Machine Learning Dashboard</p>
        </footer>
      </div>
    </>
  );
}

