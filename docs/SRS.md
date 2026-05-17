# Software Requirements Specification
## Deep Learning Approach for Face and Gait Recognition System

**Document Version:** 1.0  
**Date:** 2024-01-15  
**Status:** Approved  
**Authors:** MCA Project Team  
**Prepared for:** Department of Computer Applications  

---

## Revision History

| Version | Date | Author | Changes |
|---|---|---|---|
| 0.1 | 2023-10-01 | Project Team | Initial draft |
| 0.2 | 2023-11-15 | Project Team | Added gait recognition requirements |
| 1.0 | 2024-01-15 | Project Team | Final approved version |

---

## Table of Contents

1. Introduction  
2. Overall Description  
3. Functional Requirements  
4. Non-Functional Requirements  
5. System Architecture  
6. Database Requirements  
7. Interface Requirements  
8. Constraints and Assumptions  
9. Appendices  

---

## 1. Introduction

### 1.1 Purpose

This Software Requirements Specification (SRS) document describes the requirements for the **Deep Learning Approach for Face and Gait Recognition System**, an MCA final-year project. It establishes the functional and non-functional requirements that the system must satisfy and serves as the authoritative agreement between the project team and the project supervisor.

### 1.2 Scope

The system is a multi-modal biometric person identification platform that processes video from standard CCTV cameras and identifies individuals using a fusion of face recognition and gait recognition techniques. The system includes:

- A deep-learning-based recognition pipeline (FaceNet for face, GaitSet for gait, score-level fusion)
- A RESTful + WebSocket API backend (FastAPI/Python)
- An interactive React web dashboard for operators
- A PostgreSQL database for identity profiles, recognition logs, and alerts
- A model training and evaluation framework
- Role-based access control for system operators

The system is deployed on-premises using Docker containers and does not require cloud connectivity for its primary functions.

**Out of scope:**
- Mobile client applications
- Integration with physical access control hardware (doors, turnstiles)
- Voice or fingerprint biometrics
- Emotion or age estimation

### 1.3 Definitions, Acronyms, and Abbreviations

| Term | Definition |
|---|---|
| CCTV | Closed-Circuit Television |
| CNN | Convolutional Neural Network |
| FAR | False Acceptance Rate — fraction of impostor attempts accepted |
| FRR | False Rejection Rate — fraction of genuine attempts rejected |
| EER | Equal Error Rate — operating point where FAR = FRR |
| ROC | Receiver Operating Characteristic curve |
| AUC | Area Under the ROC Curve |
| MTCNN | Multi-Task Cascaded Convolutional Network (face detector) |
| SFS | Silhouette Feature Set (gait representation) |
| JWT | JSON Web Token |
| RBAC | Role-Based Access Control |
| API | Application Programming Interface |
| REST | Representational State Transfer |
| ORM | Object-Relational Mapping |
| WS | WebSocket |
| FPS | Frames Per Second |
| DL | Deep Learning |
| GPU | Graphics Processing Unit |
| GEI | Gait Energy Image |
| L2 | L2 (Euclidean) norm |
| MCA | Master of Computer Applications |

### 1.4 References

1. Schroff, F., Kalenichenko, D., & Philbin, J. (2015). *FaceNet: A unified embedding for face recognition and clustering.* CVPR.
2. Chao, H., et al. (2019). *GaitSet: Regarding Gait as a Set for Cross-View Gait Recognition.* AAAI.
3. Deng, J., et al. (2019). *ArcFace: Additive Angular Margin Loss for Deep Face Recognition.* CVPR.
4. Zhang, K., et al. (2016). *Joint Face Detection and Alignment using Multi-task Cascaded CNNs.* IEEE Signal Processing Letters.
5. IEEE Std 830-1998: *IEEE Recommended Practice for Software Requirements Specifications.*

### 1.5 Overview

Section 2 provides a high-level description. Sections 3–4 detail functional and non-functional requirements. Sections 5–8 address architecture, database, interface, and constraints.

---

## 2. Overall Description

### 2.1 Product Perspective

The system is a standalone, self-contained application deployed on a single server (or VM). It interfaces with:
- IP cameras via RTSP/HTTP video streams
- A PostgreSQL 16 database for persistent storage
- Redis for caching and real-time pub/sub messaging
- An optional webhook endpoint for alert notifications

The system is independent of any existing enterprise systems, though it may be integrated with HR databases in future versions.

### 2.2 Product Functions

At the highest level, the system performs:

1. **Person Enrollment** — Store biometric templates (face embeddings and gait embeddings) for known individuals.
2. **Real-Time Recognition** — Continuously process camera frames to identify persons or raise alerts for unknowns.
3. **Alert Management** — Detect security-relevant events (unknown persons, intrusions) and notify operators.
4. **Analytics and Reporting** — Provide time-series dashboards of recognition accuracy, throughput, and system health.
5. **Model Training** — Retrain or fine-tune recognition models on new data via a managed job pipeline.
6. **Access Control** — Manage operator accounts with role-based permissions.
7. **Audit Trail** — Log all system actions for compliance and forensic review.

### 2.3 User Classes and Characteristics

| User Class | Description | System Privileges |
|---|---|---|
| **System Administrator** | Manages user accounts, system config, model training. Technical background assumed. | Full access to all features including user management, model training, and system settings. |
| **Security Operator** | Monitors live feeds, reviews and resolves alerts, manages person enrollments. | View/manage persons and recognitions, resolve alerts, view analytics. Cannot manage users or train models. |
| **Viewer** | Read-only access for auditors or supervisors. | View recognition logs, alerts, and analytics. Cannot modify any data. |
| **Automated Services** | Celery workers, Nginx, monitoring agents. | API-key-based machine access to specific internal endpoints. |

### 2.4 Operating Environment

- **OS:** Linux (Ubuntu 22.04 LTS recommended); Windows Server 2022 with WSL2 supported
- **Hardware:** Minimum 8 GB RAM, NVIDIA GPU with 6 GB VRAM, 50 GB free disk
- **Network:** LAN access to IP cameras; internet connectivity optional (for updates)
- **Browsers:** Chrome 120+, Firefox 121+, Edge 120+ (Chrome preferred for WebRTC compatibility)

### 2.5 Design and Implementation Constraints

- All deep learning models must run on PyTorch 2.x
- Face embedding dimensionality fixed at 512 (FaceNet architecture requirement)
- Gait embedding dimensionality fixed at 256 (GaitSet architecture)
- Database must be PostgreSQL 16+ (for JSON operators and modern features)
- REST API must follow OpenAPI 3.1 specification
- Docker Compose v2 must be the sole deployment mechanism
- The system must not store raw biometric data after embedding extraction (configurable)

### 2.6 Assumptions and Dependencies

**Assumptions:**
- Cameras are positioned so that faces are at least 80 × 80 pixels in the captured frame
- Adequate lighting is available for face detection (>100 lux recommended)
- Enrolled persons walk in view of cameras for at least 2 seconds (≥30 frames at 15 FPS)
- NVIDIA GPU is available for inference; CPU-only inference is supported but not recommended

**Dependencies:**
- PyTorch 2.2 and CUDA 12.1
- facenet-pytorch library for MTCNN and InceptionResNet-V1
- OpenCV 4.9 for background subtraction and silhouette extraction
- FastAPI 0.111 and Uvicorn
- React 18 and Vite 5
- PostgreSQL 16 and Redis 7

---

## 3. Functional Requirements

### 3.1 User Authentication and Authorisation

#### FR-AUTH-01: User Login
**Priority:** High  
**Description:** The system shall authenticate users with username + password via a REST endpoint. On success, it shall return a short-lived JWT access token and a long-lived refresh token.  
**Input:** Username (string), password (string)  
**Output:** JWT access token (30 min expiry), refresh token (7 days), user profile  
**Error cases:** Invalid credentials (401), account locked (403), account inactive (403)

#### FR-AUTH-02: Token Refresh
**Priority:** High  
**Description:** The system shall issue a new access token given a valid refresh token without requiring re-authentication.

#### FR-AUTH-03: Logout / Token Revocation
**Priority:** Medium  
**Description:** The system shall invalidate the refresh token upon logout, preventing future use.

#### FR-AUTH-04: Role-Based Access Control
**Priority:** High  
**Description:** Every API endpoint shall enforce the minimum required role. Requests from lower-privileged accounts shall receive HTTP 403.

#### FR-AUTH-05: Account Lockout
**Priority:** Medium  
**Description:** After 5 consecutive failed login attempts, the account shall be locked for 15 minutes. The operator can manually unlock via the admin panel.

### 3.2 Person Management

#### FR-PERSON-01: Enroll Person
**Priority:** High  
**Description:** An operator shall be able to create a new person record with name, employee ID, department, and role.

#### FR-PERSON-02: Upload Face Images
**Priority:** High  
**Description:** An operator shall upload 1–10 face images per person. The system shall extract MTCNN-aligned face crops, compute FaceNet embeddings, assess quality score, and store embeddings in the database.  
**Acceptance criteria:** Quality score ≥ 0.60; at least one face detected per image.

#### FR-PERSON-03: Capture Gait Video
**Priority:** High  
**Description:** An operator shall upload a gait video (≥2 seconds, frontal or side view). The system shall extract GEI silhouettes using background subtraction and compute the GaitSet embedding.

#### FR-PERSON-04: View / Update Person
**Priority:** Medium  
**Description:** An operator shall view all persons and update name, department, role, status, and notes.

#### FR-PERSON-05: Deactivate Person
**Priority:** Medium  
**Description:** An admin shall change a person's status to 'inactive', preventing them from being matched in recognition events.

#### FR-PERSON-06: Delete Person
**Priority:** Low  
**Description:** An admin shall delete a person record along with all associated embeddings, recognition logs (anonymised), and photos (cascading DELETE).

### 3.3 Real-Time Recognition

#### FR-REC-01: Frame-Based Recognition
**Priority:** High  
**Description:** The system shall accept a single JPEG/PNG frame via HTTP POST and return a recognition result within 200 ms (face-only mode) or 500 ms (fusion mode).

#### FR-REC-02: Face Detection
**Priority:** High  
**Description:** The system shall detect all faces in a frame using MTCNN and reject detections with bounding box area < 80×80 px or confidence < 0.90.

#### FR-REC-03: Face Embedding and Matching
**Priority:** High  
**Description:** For each detected face, the system shall compute a 512-dimensional L2-normalised FaceNet embedding and find the nearest-neighbour in the stored embedding database using cosine similarity. A match is declared if similarity ≥ FACE_THRESHOLD (default 0.70).

#### FR-REC-04: Gait Silhouette Extraction
**Priority:** High  
**Description:** The system shall apply OpenCV MOG2 background subtraction to extract binary silhouettes from gait video sequences.

#### FR-REC-05: Gait Embedding and Matching
**Priority:** High  
**Description:** Given ≥30 silhouette frames, the system shall compute a 256-dimensional GaitSet embedding and match against stored gait embeddings using cosine similarity.

#### FR-REC-06: Score Fusion
**Priority:** High  
**Description:** The system shall combine face score (S_face) and gait score (S_gait) into a fused score: S_fusion = w_face × S_face + w_gait × S_gait, where default weights are 0.65 and 0.35. The person is identified if S_fusion ≥ FUSION_THRESHOLD.

#### FR-REC-07: Recognition Logging
**Priority:** High  
**Description:** Every recognition event (identified or not) shall be persisted to the recognition_logs table with person_id, confidence scores, bounding box, camera_id, timestamp, and processing latency.

#### FR-REC-08: Live WebSocket Stream
**Priority:** High  
**Description:** The system shall accept WebSocket connections on `/ws/recognition/{camera_id}`. Clients may stream base64-encoded frames; the server shall push recognition results as JSON within 200 ms.

#### FR-REC-09: Multi-Camera Support
**Priority:** Medium  
**Description:** The system shall support up to 4 simultaneous camera streams without degrading per-stream throughput below 10 FPS.

### 3.4 Alert Management

#### FR-ALERT-01: Trigger Alert on Unknown Person
**Priority:** High  
**Description:** When a recognition event results in `is_identified = false` and fusion confidence < 0.50, the system shall automatically create an alert of type `unknown_person` with severity `high`.

#### FR-ALERT-02: Trigger Intrusion Alert
**Priority:** High  
**Description:** When an unknown person is detected in a camera tagged as `restricted_area`, the system shall create an alert of type `intrusion` with severity `critical`.

#### FR-ALERT-03: List and Filter Alerts
**Priority:** High  
**Description:** Operators shall filter alerts by severity, type, camera, resolved status, and date range.

#### FR-ALERT-04: Resolve Alert
**Priority:** High  
**Description:** An operator shall mark an alert as resolved with an optional resolution note. The system shall record `resolved_by` and `resolved_at`.

#### FR-ALERT-05: Webhook Notification
**Priority:** Medium  
**Description:** When a `critical` or `high` alert is created, the system shall POST a JSON payload to the configured `ALERT_WEBHOOK_URL` within 5 seconds, respecting a configurable cooldown period.

### 3.5 Analytics and Reporting

#### FR-ANA-01: Overview Dashboard
**Priority:** High  
**Description:** The system shall provide a dashboard showing: total recognitions today, identified/unknown counts, active unresolved alerts, average confidence, average latency, enrolled person count, active camera count.

#### FR-ANA-02: Daily Trend Chart
**Priority:** Medium  
**Description:** The system shall display a line chart of daily recognition counts and confidence scores over a configurable date range (default: last 7 days).

#### FR-ANA-03: Camera-Level Statistics
**Priority:** Medium  
**Description:** Per-camera FPS, latency, and recognition accuracy available in real time.

#### FR-ANA-04: Performance Metrics Export
**Priority:** Low  
**Description:** Analytics data shall be exportable as CSV.

### 3.6 Model Training

#### FR-TRAIN-01: Submit Training Job
**Priority:** Medium  
**Description:** An admin shall submit a training job (face / gait / fusion) via the API, specifying dataset path, hyperparameters, and output path.

#### FR-TRAIN-02: Monitor Training Progress
**Priority:** Medium  
**Description:** The system shall provide real-time training progress (current epoch, loss, accuracy) via a WebSocket endpoint and persistent status via REST.

#### FR-TRAIN-03: Cancel Training Job
**Priority:** Medium  
**Description:** An admin shall cancel a running training job. The Celery task is revoked, status set to `cancelled`.

#### FR-TRAIN-04: Training History
**Priority:** Low  
**Description:** All training jobs (including hyperparameters, final metrics, and logs) are persistently stored and queryable.

### 3.7 System Administration

#### FR-ADMIN-01: User Management
**Priority:** High  
**Description:** Admin shall create, update, activate/deactivate, and reset passwords for user accounts.

#### FR-ADMIN-02: Camera Configuration
**Priority:** Medium  
**Description:** Admin shall register, update, and deactivate camera configurations (stream URL, location, resolution).

#### FR-ADMIN-03: System Health Monitoring
**Priority:** Medium  
**Description:** The system shall expose a `/health` endpoint returning HTTP 200 with CPU, GPU, memory utilisation, and database connectivity status.

#### FR-ADMIN-04: Audit Log Access
**Priority:** Medium  
**Description:** Admin shall view a paginated audit log of all create/update/delete operations.

---

## 4. Non-Functional Requirements

### 4.1 Performance Requirements

| ID | Requirement |
|---|---|
| NFR-PERF-01 | Face detection + embedding extraction shall complete in ≤ 100 ms per frame on the reference GPU. |
| NFR-PERF-02 | End-to-end recognition (receive frame → return result) shall complete in ≤ 200 ms for face-only mode. |
| NFR-PERF-03 | Fusion recognition (face + gait) shall complete in ≤ 500 ms. |
| NFR-PERF-04 | The system shall sustain ≥ 10 FPS per camera stream with ≤ 4 simultaneous streams. |
| NFR-PERF-05 | Embedding nearest-neighbour search over 10,000 stored persons shall complete in ≤ 10 ms. |
| NFR-PERF-06 | The API shall handle ≥ 100 concurrent REST requests without returning 5xx errors. |
| NFR-PERF-07 | Database queries on recognition_logs (30-day window) shall return in ≤ 500 ms. |

### 4.2 Accuracy Requirements

| ID | Requirement |
|---|---|
| NFR-ACC-01 | Face recognition FAR shall be ≤ 0.5% on the LFW benchmark. |
| NFR-ACC-02 | Face recognition FRR shall be ≤ 2.0% on the LFW benchmark. |
| NFR-ACC-03 | Gait recognition Rank-1 accuracy shall be ≥ 85% on CASIA-B. |
| NFR-ACC-04 | Fusion system EER shall be ≤ 1.0% on the combined benchmark. |
| NFR-ACC-05 | Face detection recall shall be ≥ 95% for frontal faces at ≥ 80×80 px. |

### 4.3 Security Requirements

| ID | Requirement |
|---|---|
| NFR-SEC-01 | All passwords shall be hashed using bcrypt with a minimum cost factor of 12. |
| NFR-SEC-02 | All API endpoints (except `/health` and `/auth/login`) shall require a valid JWT. |
| NFR-SEC-03 | HTTPS (TLSv1.2+) shall be enforced in the production deployment. |
| NFR-SEC-04 | The system shall reject authentication attempts from locked accounts regardless of credential correctness. |
| NFR-SEC-05 | SQL queries shall use parameterised statements exclusively; no string interpolation of user input. |
| NFR-SEC-06 | The admin panel shall be rate-limited to 5 login requests per minute per IP. |
| NFR-SEC-07 | Refresh tokens shall be stored as SHA-256 hashes in the database, not in plaintext. |
| NFR-SEC-08 | All data-modification operations shall be recorded in the immutable audit_log table. |

### 4.4 Availability and Reliability

| ID | Requirement |
|---|---|
| NFR-AVAIL-01 | The system shall achieve ≥ 99% uptime during normal operational hours. |
| NFR-AVAIL-02 | Individual service failures shall be isolated; the recognition pipeline shall continue if the training subsystem is unavailable. |
| NFR-AVAIL-03 | Unresolved alerts shall be preserved across system restarts. |
| NFR-AVAIL-04 | Daily automated database backups shall be performed with ≥ 30-day retention. |

### 4.5 Scalability

| ID | Requirement |
|---|---|
| NFR-SCALE-01 | The recognition pipeline shall support horizontal scaling by adding more GPU-equipped backend workers. |
| NFR-SCALE-02 | The embedding search shall remain within NFR-PERF-05 performance bounds for up to 50,000 enrolled persons using pgvector IVFFlat indexing. |
| NFR-SCALE-03 | The database schema shall not require structural changes to add new camera streams. |

### 4.6 Maintainability

| ID | Requirement |
|---|---|
| NFR-MAINT-01 | The backend shall achieve ≥ 80% unit test coverage measured by pytest-cov. |
| NFR-MAINT-02 | All Python code shall pass ruff lint checks with zero errors. |
| NFR-MAINT-03 | All JavaScript code shall pass ESLint checks with zero errors. |
| NFR-MAINT-04 | Schema changes shall be managed through versioned Alembic migrations. |
| NFR-MAINT-05 | Model weights shall be versioned and referenced by name in the database, not hard-coded. |

### 4.7 Usability

| ID | Requirement |
|---|---|
| NFR-USE-01 | The dashboard shall display recognition results within 1 second of an event occurring. |
| NFR-USE-02 | Alert badges shall update in real-time without page reload. |
| NFR-USE-03 | The system shall render correctly on screen widths ≥ 1280 px. |
| NFR-USE-04 | Person enrollment (upload photos + gait video) shall be completable in ≤ 5 minutes per person. |

---

## 5. System Architecture

### 5.1 Architectural Style

The system follows a **layered microservice-inspired monolith** architecture within Docker Compose:

- **Presentation layer:** React SPA served by Nginx
- **API layer:** FastAPI handling REST + WebSocket
- **Business logic layer:** Recognition pipeline services (face, gait, fusion)
- **Persistence layer:** PostgreSQL (relational data + embeddings) + Redis (cache, pub/sub)
- **Asynchronous processing layer:** Celery workers for training, notifications

### 5.2 Component Responsibilities

| Component | Responsibility |
|---|---|
| Nginx | TLS termination, reverse proxy, rate limiting, gzip, static files |
| FastAPI Backend | REST API, WebSocket, authentication, orchestration |
| Face Service | MTCNN detection, FaceNet embedding, cosine similarity search |
| Gait Service | MOG2 silhouette extraction, GaitSet embedding, gait matching |
| Fusion Service | Score combination, threshold comparison, result assembly |
| Alert Service | Alert creation, severity routing, webhook dispatch |
| Celery Worker | Async training jobs, periodic cleanup, notification retries |
| PostgreSQL | Relational data, embeddings (FLOAT8[]), indexes, audit log |
| Redis | JWT session cache, WebSocket pub/sub, Celery broker/backend |

---

## 6. Database Requirements

### 6.1 Tables

| Table | Description |
|---|---|
| users | Application operator accounts |
| cameras | Registered camera configurations |
| persons | Enrolled individuals |
| face_embeddings | 512-d FaceNet embedding vectors per person |
| gait_embeddings | 256-d GaitSet embedding vectors per person |
| recognition_logs | Immutable recognition event log |
| alerts | Security and system alerts |
| system_metrics | Time-series performance metrics |
| training_jobs | ML training job records |
| audit_log | Compliance audit trail |
| access_tokens | Refresh token store (revocation support) |

### 6.2 Integrity Constraints

- All primary keys are UUID v4
- Foreign keys use ON DELETE CASCADE for embeddings (person deleted → embeddings deleted)
- Foreign keys use ON DELETE SET NULL for recognition_logs.person_id (preserves event record)
- CHECK constraints enforce enumerated column values (role, status, severity, etc.)
- Timestamps default to NOW() at INSERT and are updated automatically via trigger for mutable tables

### 6.3 Indexing Strategy

- DESC timestamp indexes on high-volume append-only tables (recognition_logs, alerts, system_metrics)
- Composite (person_id, is_primary) partial index for primary embedding fast lookup
- Composite (metric_name, timestamp DESC) for time-series queries

---

## 7. Interface Requirements

### 7.1 User Interfaces

- Web dashboard accessible via any modern browser on port 80 (HTTPS on port 443 in production)
- Responsive layout minimum width 1280 px
- Live camera feed rendered via HTML5 Canvas / Blob URLs
- Real-time notifications via browser toast (no polling)

### 7.2 Hardware Interfaces

- IP cameras via RTSP/HTTP streams using OpenCV VideoCapture
- NVIDIA GPU via CUDA 12.1 through PyTorch device API
- Host filesystem for model weights and uploaded files (Docker volume)

### 7.3 Software Interfaces

- **Database:** PostgreSQL 16 via SQLAlchemy 2.0 asyncpg driver
- **Cache:** Redis 7 via redis-py (asyncio client)
- **Task queue:** Celery 5.3 with Redis broker
- **ML framework:** PyTorch 2.2 with torchvision and facenet-pytorch
- **Frontend ↔ Backend:** Axios HTTP client for REST; native WebSocket for streaming

### 7.4 Communication Interfaces

- REST API: JSON over HTTP/1.1 and HTTP/2 (via Nginx)
- WebSocket: Binary/text frames, JSON-serialised results
- Internal services: Docker network bridge, service DNS names
- Outbound alerts: HTTPS POST to configurable webhook URL

---

## 8. Constraints and Assumptions

### 8.1 Regulatory and Compliance Constraints

- Biometric data (face embeddings) is personal sensitive data under GDPR Article 9. Operators are responsible for obtaining appropriate consent from enrolled individuals.
- The audit_log provides an immutable record of all data access for compliance purposes.
- Raw face images shall not be stored longer than required; the system supports deleting source images after embedding extraction.

### 8.2 Technical Constraints

- The system requires an NVIDIA GPU for real-time inference; CPU-only mode supports only 2–3 FPS per stream, insufficient for real-time use.
- Gait recognition requires unobstructed full-body views; it is ineffective at ranges > 15 metres without high-resolution cameras.
- The minimum supported Python version is 3.11 due to asyncio improvements.

### 8.3 Assumptions

- Enrolled persons have consented to biometric data collection and storage.
- Camera placement satisfies minimum face-size requirements (80 px) in the target operating zone.
- The server hardware meets the minimum specifications listed in Section 2.4.
- Database backup verification (restore testing) is performed at least monthly by the administrator.

---

## Appendix A: Use Case Summary

| UC-ID | Use Case | Actor | Priority |
|---|---|---|---|
| UC-01 | Login to System | All Users | High |
| UC-02 | Enroll New Person | Operator, Admin | High |
| UC-03 | Upload Face Images | Operator, Admin | High |
| UC-04 | Upload Gait Video | Operator, Admin | High |
| UC-05 | View Live Recognition Feed | Operator, Admin | High |
| UC-06 | Receive Recognition Result | System | High |
| UC-07 | View and Resolve Alert | Operator, Admin | High |
| UC-08 | View Analytics Dashboard | All Users | Medium |
| UC-09 | Launch Training Job | Admin | Medium |
| UC-10 | Monitor Training Progress | Admin | Medium |
| UC-11 | Manage User Accounts | Admin | Medium |
| UC-12 | Configure Cameras | Admin | Medium |
| UC-13 | Export Analytics CSV | All Users | Low |
| UC-14 | View Audit Log | Admin | Medium |
| UC-15 | Back Up Database | Admin | Medium |
