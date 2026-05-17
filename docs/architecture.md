# System Architecture
## Deep Learning Approach for Face and Gait Recognition

---

## 1. High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     CLIENT LAYER (Browser)                          │
│                                                                     │
│   ┌─────────────┐  ┌──────────────┐  ┌──────────────────────────┐  │
│   │ Live Monitor│  │  Dashboard   │  │  Analytics / Alerts /    │  │
│   │ (WebSocket) │  │  (REST API)  │  │  Persons / Training      │  │
│   └──────┬──────┘  └──────┬───────┘  └────────────┬─────────────┘  │
│          │                │                        │                │
└──────────┼────────────────┼────────────────────────┼────────────────┘
           │ WS             │ HTTP/REST              │ HTTP/REST
           ▼                ▼                        ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    API GATEWAY LAYER (FastAPI)                      │
│                                                                     │
│  ┌────────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐            │
│  │ /ws/recog  │ │ /auth/*  │ │/person/* │ │/analytic/│            │
│  │ /ws/alerts │ │ /train/* │ │/alerts/* │ │  ...     │            │
│  └────────────┘ └──────────┘ └──────────┘ └──────────┘            │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────┐      │
│  │              Middleware Stack                              │      │
│  │  CORS | JWT Auth | Request Logging | Rate Limiting        │      │
│  └──────────────────────────────────────────────────────────┘      │
└─────────────────────────────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      AI INFERENCE ENGINE                            │
│                                                                     │
│  ┌─────────────────────┐      ┌─────────────────────────────────┐  │
│  │  FACE PIPELINE       │      │    GAIT PIPELINE                │  │
│  │                     │      │                                  │  │
│  │  Frame → MTCNN      │      │  Frame Seq → YOLOv8             │  │
│  │      → FaceNet      │      │           → MOG2 Silhouette     │  │
│  │      → ArcFace      │      │           → SilhouetteCNN       │  │
│  │      → Embedding    │      │           → GaitLSTM            │  │
│  │      → Cosine Sim   │      │           → Embedding           │  │
│  └──────────┬──────────┘      └────────────┬────────────────────┘  │
│             │                               │                       │
│             └───────────┬───────────────────┘                       │
│                         ▼                                           │
│              ┌─────────────────────┐                                │
│              │   FUSION MODULE     │                                │
│              │  Weighted / Adaptive│                                │
│              │  Decision Fusion    │                                │
│              └─────────┬───────────┘                                │
│                        │                                            │
└────────────────────────┼────────────────────────────────────────────┘
                         │
           ┌─────────────┴────────────────┐
           ▼                              ▼
┌────────────────────┐          ┌─────────────────────┐
│  PostgreSQL DB     │          │  Redis Cache         │
│                    │          │                      │
│  users             │          │  Sessions            │
│  persons           │          │  Embeddings Cache    │
│  face_embeddings   │          │  Rate Limiting       │
│  gait_embeddings   │          │                      │
│  recognition_logs  │          └─────────────────────┘
│  alerts            │
│  training_jobs     │          ┌─────────────────────┐
│  cameras           │          │  Celery Worker       │
└────────────────────┘          │                      │
                                │  train_face_model    │
                                │  train_gait_model    │
                                └─────────────────────┘
```

---

## 2. Component Details

### 2.1 Frontend (React.js)

| Component | Technology | Responsibility |
|-----------|-----------|----------------|
| Routing | react-router-dom v6 | SPA navigation with lazy loading |
| State | Zustand | Auth store, alert store |
| Data Fetching | @tanstack/react-query | API cache, auto-refetch |
| Real-time | WebSocket (native) | Live recognition stream |
| Charts | Recharts | Analytics visualization |
| Webcam | react-webcam | Camera capture |
| Styling | Tailwind CSS | Dark theme UI |

### 2.2 Backend (FastAPI)

| Module | File | Responsibility |
|--------|------|----------------|
| Auth | routers/auth.py | JWT login, register, refresh |
| Persons | routers/person.py | CRUD + face enrollment |
| Recognition | routers/recognition.py | Frame processing + WS stream |
| Alerts | routers/alerts.py | Alert CRUD + WS broadcast |
| Analytics | routers/analytics.py | Metrics, daily/hourly stats |
| Training | routers/training.py | Celery job dispatch |

### 2.3 AI Services

| Service | Model | Input | Output |
|---------|-------|-------|--------|
| Face Recognition | FaceNet (ResNet50 + ArcFace) | 160×160 RGB | 512-dim embedding |
| Person Detection | YOLOv8n | Any resolution frame | Bounding boxes |
| Gait Recognition | CNN+LSTM | 30 × 128×128 silhouettes | 256-dim embedding |
| Fusion | Weighted / Adaptive | Two confidence scores | Fused score + identity |

---

## 3. Data Flow — Recognition Request

```
Browser                 Backend              AI Engine           Database
   │                       │                     │                   │
   │──── WS frame ─────────>│                     │                   │
   │                       │──── detect faces ───>│                   │
   │                       │<─── face bboxes ─────│                   │
   │                       │──── extract emb ────>│                   │
   │                       │<─── 512-dim vec ─────│                   │
   │                       │──── fetch embeddings──────────────────>  │
   │                       │<─── person embeddings──────────────────  │
   │                       │──── cosine match ───>│                   │
   │                       │<─── face result ─────│                   │
   │                       │──── detect persons ─>│                   │
   │                       │<─── person bboxes ───│                   │
   │                       │──── extract gait ───>│                   │
   │                       │<─── 256-dim vec ─────│                   │
   │                       │──── gait match ─────>│                   │
   │                       │<─── gait result ─────│                   │
   │                       │──── fusion ─────────>│                   │
   │                       │<─── fused result ────│                   │
   │                       │────── log result ─────────────────────>  │
   │                       │────── check alerts ───────────────────>  │
   │<── WS recognition result──│                   │                   │
   │<── WS alert (if unknown)──│                   │                   │
```

---

## 4. Database Schema Overview

```
users ─────────────────── persons
  │                          │
  │ (created_by)             ├── face_embeddings
  │                          │
  ├── training_jobs          └── gait_embeddings
  │
  └── alerts ←────────────── recognition_logs ←── cameras
       │ (resolved_by)              │
       └─ (FK: recognition_log_id)  └── (FK: person_id, camera_id)

system_metrics (standalone timeseries)
```

---

## 5. Deployment Architecture

```
Internet
    │
    ▼
┌──────────┐
│  Nginx   │  ← Reverse proxy, SSL termination, static files
│  :80/443 │
└────┬─────┘
     │
     ├── /        → Frontend (React, port 3000)
     ├── /api/    → Backend (FastAPI, port 8000)
     └── /ws/     → WebSocket (FastAPI, port 8000)

┌────────────────────────────────────────────┐
│            Docker Compose Network          │
│                                            │
│  ┌─────────┐  ┌──────────┐  ┌──────────┐  │
│  │Frontend │  │ Backend  │  │ Celery   │  │
│  │  :3000  │  │  :8000   │  │ Worker   │  │
│  └─────────┘  └────┬─────┘  └────┬─────┘  │
│                    │              │        │
│          ┌─────────┴──────────────┘        │
│          ▼                                 │
│  ┌────────────┐  ┌──────────┐              │
│  │ PostgreSQL │  │  Redis   │              │
│  │   :5432    │  │  :6379   │              │
│  └────────────┘  └──────────┘              │
└────────────────────────────────────────────┘
```

---

## 6. Technology Decision Rationale

| Decision | Alternative | Why Chosen |
|----------|-------------|------------|
| FastAPI | Flask, Django | Native async, auto-docs, WebSocket |
| PostgreSQL | MySQL, SQLite | JSONB, UUID, rich indexing |
| React | Vue, Angular | Largest ecosystem, component model |
| PyTorch | TensorFlow | Dynamic graphs, research-friendly |
| FaceNet | DeepFace | Proven accuracy, open-source weights |
| YOLOv8 | Faster-RCNN | Real-time speed, easy deployment |
| Docker | Bare metal | Reproducible, environment isolation |
| Tailwind | Material UI | Full control, dark mode, smaller bundle |
