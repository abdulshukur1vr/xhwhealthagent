# xhwhealthagent - Hardware Health Agent

## Overview

xhwhealthagent is a modular hardware health monitoring agent designed to collect system telemetry, store historical hardware data, detect anomalies, and predict hardware failures using machine learning.

The design goal is to keep all components **plug-and-play** so new collectors, storage engines, AI models, and alert systems can be added without modifying existing functionality.

---

# Architecture Overview

```text
Hardware
   |
   v
Collectors
   |
   v
Telemetry Model
   |
   v
Event Pipeline
   |
   +----------------+
   |                |
   v                v
SQLite             CSV
Storage            Storage
   |
   v
Feature Engineering
   |
   v
AI Prediction Engine
   |
   v
Health Score
   |
   v
Alerts / Dashboard
```

---

# Project Structure

```text
xhwhealthagent/

├── run.sh
├── requirements.txt
├── README.md
│
├── config/
│   └── agent.yaml
│
├── data/
│   ├── telemetry.db
│   ├── telemetry.csv
│   └── backups/
│
├── logs/
│
└── src/

    ├── main.py

    ├── collector/
    │
    │   ├── base.py
    │   ├── models.py
    │   ├── factory.py
    │   │
    │   ├── common/
    │   │   ├── cpu.py
    │   │   ├── memory.py
    │   │   ├── disk.py
    │   │   └── network.py
    │   │
    │   └── platform/
    │       ├── macos.py
    │       ├── linux.py
    │       └── windows.py
    │
    ├── storage/
    │   ├── sqlite_writer.py
    │   ├── csv_writer.py
    │   ├── archive.py
    │   └── schema.py
    │
    ├── events/
    │   ├── event.py
    │   └── bus.py
    │
    ├── processing/
    │   ├── validator.py
    │   └── feature_engineering.py
    │
    ├── ai/
    │   ├── model.py
    │   ├── cnn_lstm.py
    │   └── predictor.py
    │
    ├── alerts/
    │   └── manager.py
    │
    └── utils/
        ├── config.py
        └── logging.py
```

---

# System Design - 10 Steps

## Step 1 - Application Startup

`src/main.py` is the entry point for the agent.

Responsibilities:

- Start the application.
- Load configuration.
- Initialize plugins.
- Start collectors.
- Start storage services.
- Maintain the agent lifecycle.

Flow:

```text
run.sh
   |
   v
src/main.py
```

---

# Step 2 - Hardware Data Collection

The collector layer gathers raw system information.

Supported platforms:

- macOS
- Linux
- Windows

Common collectors:

```text
CPU
Memory
Disk
Network
```

Platform-specific collectors:

```text
macOS
    sysctl
    vm_stat
    ioreg
    smartctl


Linux
    /proc
    /sys
    smartctl
    nvme-cli


Windows
    WMI
    PowerShell
    Windows Event Logs
```

Collectors only collect data. They do not store or analyze data.

---

# Step 3 - Telemetry Data Model

All collectors return the same telemetry structure.

Example:

```json
{
    "timestamp": "2026-07-14T12:00:00Z",

    "hostname": "server01",

    "cpu": {
        "usage_percent": 45
    },

    "memory": {
        "percent": 60
    },

    "disk": {
        "read_errors": 0
    },

    "network": {
        "tx_errors": 0,
        "rx_errors": 0
    }
}
```

This allows the same processing pipeline for every operating system.

---

# Step 4 - Event Pipeline

Collectors publish telemetry events.

Components communicate through events instead of direct dependencies.

Example:

```text
Collector

   |
   v

Telemetry Event

   |
   +------------+
   |            |
   v            v

SQLite       CSV

   |
   v

AI Engine
```

Benefits:

- Loose coupling.
- Easy plugin addition.
- Independent component upgrades.

---

# Step 5 - Data Storage

The agent stores telemetry in multiple formats.

## SQLite

Purpose:

- Fast queries.
- Historical analysis.
- Dashboard backend.

Example:

```sql
SELECT *
FROM telemetry
WHERE disk_errors > 0;
```

---

## CSV

Purpose:

- Human-readable data.
- Machine learning datasets.
- Data export.

Example:

```csv
timestamp,cpu,memory,disk_errors
2026-07-14,45,60,0
```

---

# Step 6 - Data Backup and Rotation

The agent never deletes telemetry data.

Rotation process:

```text
data/

telemetry.csv

      |
      v

backup/

2026/
07/

telemetry_202607.csv
```

Backup features:

- Timestamped archives.
- Compression.
- Long-term storage.
- Future model training data.

---

# Step 7 - Feature Engineering

Raw telemetry is converted into AI-ready features.

Examples:

Raw:

```text
CPU = 80%
```

Generated features:

```text
CPU average last hour
CPU trend
CPU variance
CPU spike count
```

Additional features:

- Temperature increase rate.
- Disk error frequency.
- Network error trends.
- Memory pressure patterns.
- Hardware aging indicators.

---

# Step 8 - AI Prediction Engine

The AI layer predicts hardware health.

Models:

```text
CNN

LSTM

CNN-LSTM

Autoencoder

Isolation Forest
```

Input:

```text
Historical telemetry window
```

Output:

```json
{
    "health_score": 72,

    "risk": "medium",

    "prediction":
    "disk failure probability increasing"
}
```

---

# Step 9 - Alert and Monitoring Layer

The alert system consumes health events.

Possible outputs:

```text
Console

Email

Webhook

MQTT

Dashboard

REST API
```

Example:

```text
WARNING:

SSD health degradation detected.

Recommended action:

Replace drive within 30 days.
```

---

# Step 10 - Multi-System Expansion

The design supports monitoring many machines.

Example:

```text
Laptop
   |
Server
   |
NAS
   |
Workstation

      |
      v

Central Health Database
```

Each agent:

- Collects local telemetry.
- Sends standardized events.
- Shares health information.

The same AI model can learn from an entire hardware fleet.

---

# Development Roadmap

## Phase 1 - Collection

Completed:

- Telemetry model
- CPU collector
- Memory collector
- Disk collector
- Network collector
- macOS support

Next:

- Linux validation
- Windows validation
- SMART/NVMe collection

---

## Phase 2 - Storage

- SQLite writer
- CSV writer
- Backup manager
- Data rotation

---

## Phase 3 - Framework

- Event bus
- Plugin manager
- Configuration system
- Logging

---

## Phase 4 - Machine Learning

- Dataset generation
- Feature engineering
- CNN-LSTM model
- Failure prediction

---

## Phase 5 - Operations

- Dashboard
- REST API
- Alerts
- Multi-machine monitoring

---

# Design Principles

1. Never lose telemetry data.
2. Keep collectors independent from storage.
3. Keep AI independent from data collection.
4. Use versioned schemas.
5. Add new functionality through plugins.
6. Keep backward compatibility.
7. Store raw data before processing.
8. Support multiple operating systems.
9. Make failures isolated and recoverable.
10. Design for future hardware generations.



# AI Health Prediction Pipeline

The hardware health analysis pipeline combines telemetry collection, feature engineering, multiple AI models, and a unified health decision layer.

```text
                         Telemetry
                             |
                             v
                  Feature Engineering
                             |
              +--------------+--------------+
              |                             |
              v                             v
      Isolation Forest                 CNN-LSTM
              |                             |
              v                             v
      HealthPrediction              HealthPrediction
              |                             |
              +--------------+--------------+
                             |
                             v
                     HealthManager
                             |
                             v
              Final Hardware Health Status
                             |
              +--------------+--------------+
              |                             |
              v                             v
           Alerts                     Dashboard
```

## Pipeline Description

### 1. Telemetry

Hardware collectors gather raw system information:

- CPU usage
- Memory utilization
- Disk errors
- Network errors
- Temperature
- Hardware-specific metrics

Telemetry is stored as a standardized `TelemetryRecord` object.

---

### 2. Feature Engineering

Raw telemetry is converted into machine-learning features.

Examples:

```
CPU usage
    |
    +--> average
    +--> maximum
    +--> variance
    +--> trend
    +--> spike count
```

Generated features become the input for AI models.

---

### 3. AI Prediction Models

The system supports multiple independent AI models.

## Isolation Forest

Purpose:

- Detect unusual hardware behavior.
- Identify telemetry patterns outside normal operation.

Input:

```
Engineered telemetry features
```

Output:

```
HealthPrediction
```

---

## CNN-LSTM

Purpose:

- Learn historical hardware behavior.
- Detect degradation trends.
- Predict future health.

Input:

```
Telemetry sequence window

Example:

60 samples x 5 features
```

Output:

```
HealthPrediction
```

---

### 4. HealthPrediction

All AI models return the same prediction format.

Example:

```json
{
    "health_score": 0.92,
    "risk": "low",
    "failure_probability": 0.08,
    "prediction": "Hardware operating normally",
    "recommendation": "Continue normal monitoring"
}
```

This allows new AI models to be added without changing the rest of the system.

---

### 5. HealthManager

The HealthManager combines predictions from all AI models.

Responsibilities:

- Aggregate model results.
- Compare health scores.
- Determine overall risk.
- Produce final hardware health status.

Example:

Input:

```
CNN-LSTM:
    health_score = 0.92

Isolation Forest:
    health_score = 0.75
```

Output:

```
Final Health Score:
0.835

Status:
HEALTHY

Risk:
MEDIUM
```

---

### 6. Final Hardware Health Status

The final health result becomes the central decision point for the system.

Example:

```json
{
    "health_score": 0.835,
    "status": "HEALTHY",
    "risk": "medium",
    "prediction": "Minor anomaly detected",
    "recommendation": "Increase monitoring frequency"
}
```

---

### 7. Alerts and Dashboard

The final health status is consumed by operational components.

Possible outputs:

```
HealthManager
       |
       +--> Email Alerts
       |
       +--> Webhooks
       |
       +--> MQTT
       |
       +--> Dashboard
       |
       +--> REST API
```

Examples:

```
WARNING:

SSD error rate increasing.

Recommended action:

Inspect storage device.
```

The same health pipeline can support:

- Individual machines
- Servers
- Workstations
- Hardware fleets
```
