# Entity-Relationship Diagram
## Face and Gait Recognition System — Database Design

---

## 1. ER Diagram (ASCII)

```
┌───────────────────┐         ┌──────────────────────┐
│       USERS       │         │       PERSONS         │
├───────────────────┤         ├──────────────────────┤
│ id (UUID) PK      │◄──┐     │ id (UUID) PK          │
│ username UNIQUE   │   │     │ name VARCHAR(100)     │
│ email UNIQUE      │   │     │ employee_id UNIQUE    │
│ hashed_password   │   └─────│ created_by (FK→users) │
│ role ENUM         │         │ department VARCHAR     │
│ is_active BOOL    │         │ role VARCHAR           │
│ created_at        │         │ status ENUM           │
│ updated_at        │         │ photo_path            │
│ last_login        │         │ notes TEXT            │
└────────┬──────────┘         │ created_at            │
         │                    │ updated_at            │
         │                    └──────────┬────────────┘
         │                               │
         │ 1                         1   │
         │                               │
         ▼ *                         *   ▼
┌───────────────────┐         ┌──────────────────────┐
│  TRAINING_JOBS    │         │   FACE_EMBEDDINGS     │
├───────────────────┤         ├──────────────────────┤
│ id (UUID) PK      │         │ id (UUID) PK          │
│ job_type ENUM     │         │ person_id (FK→persons)│
│ status ENUM       │         │ embedding FLOAT8[]    │
│ started_by FK     │         │ embedding_model       │
│ dataset_path      │         │ image_path            │
│ model_output_path │         │ quality_score FLOAT   │
│ config JSONB      │         │ is_primary BOOL       │
│ metrics JSONB     │         │ created_at            │
│ logs TEXT         │         └──────────────────────┘
│ started_at        │
│ completed_at      │         ┌──────────────────────┐
│ created_at        │         │   GAIT_EMBEDDINGS     │
└───────────────────┘         ├──────────────────────┤
                              │ id (UUID) PK          │
                              │ person_id (FK→persons)│
                              │ embedding FLOAT8[]    │
                              │ embedding_model       │
                              │ video_path            │
                              │ sequence_length INT   │
                              │ quality_score FLOAT   │
                              │ is_primary BOOL       │
                              │ created_at            │
                              └──────────────────────┘

┌──────────────────┐           ┌──────────────────────┐
│     CAMERAS      │           │   RECOGNITION_LOGS   │
├──────────────────┤           ├──────────────────────┤
│ id VARCHAR PK    │◄──────────│ camera_id (FK)        │
│ name VARCHAR     │           │ id (UUID) PK          │
│ location VARCHAR │         ┌─│ person_id (FK→persons)│
│ stream_url       │         │ │ recognition_type ENUM │
│ is_active BOOL   │         │ │ face_confidence FLOAT │
│ config JSONB     │         │ │ gait_confidence FLOAT │
│ created_at       │         │ │ fusion_confidence FLOAT│
└──────────────────┘         │ │ is_identified BOOL    │
                             │ │ frame_path            │
                             │ │ bounding_box JSONB    │
                             │ │ processing_time_ms    │
                             │ │ timestamp             │
                             │ └──────────┬────────────┘
                             │             │
                             │             │ 1
                             │             │
                             │             ▼ 0..*
                             │  ┌──────────────────────┐
                             │  │       ALERTS          │
                             │  ├──────────────────────┤
                             │  │ id (UUID) PK          │
                             │  │ alert_type ENUM       │
                             │  │ severity ENUM         │
                             │  │ description TEXT      │
                             │  │ recognition_log_id FK │
                             │  │ camera_id             │
                             │  │ is_resolved BOOL      │
                             │  │ resolved_by (FK→users)│
                             │  │ resolved_at           │
                             │  │ metadata JSONB        │
                             │  │ created_at            │
                             └──└──────────────────────┘

┌──────────────────────────┐
│     SYSTEM_METRICS        │
├──────────────────────────┤
│ id (UUID) PK              │
│ metric_name VARCHAR(100)  │
│ metric_value FLOAT        │
│ unit VARCHAR              │
│ camera_id VARCHAR         │
│ timestamp                 │
└──────────────────────────┘
```

---

## 2. Table Specifications

### USERS

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| id | UUID | PK, DEFAULT uuid_generate_v4() | Unique identifier |
| username | VARCHAR(50) | UNIQUE, NOT NULL | Login username |
| email | VARCHAR(100) | UNIQUE, NOT NULL | Email address |
| hashed_password | VARCHAR(255) | NOT NULL | bcrypt hash |
| role | VARCHAR(20) | CHECK(IN('admin','operator','viewer')) | Access level |
| is_active | BOOLEAN | DEFAULT TRUE | Account enabled flag |
| created_at | TIMESTAMPTZ | DEFAULT NOW() | Registration time |
| updated_at | TIMESTAMPTZ | DEFAULT NOW() | Last modification |
| last_login | TIMESTAMPTZ | NULL | Last login timestamp |

### PERSONS

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| id | UUID | PK | Unique identifier |
| name | VARCHAR(100) | NOT NULL | Full name |
| employee_id | VARCHAR(50) | UNIQUE, NULL | Optional employee ID |
| department | VARCHAR(100) | NULL | Department/unit |
| role | VARCHAR(100) | NULL | Job role/title |
| status | VARCHAR(20) | CHECK(IN('active','inactive','unknown')) | Current status |
| photo_path | VARCHAR(500) | NULL | Uploaded photo path |
| notes | TEXT | NULL | Additional notes |
| created_at | TIMESTAMPTZ | DEFAULT NOW() | Registration time |
| updated_at | TIMESTAMPTZ | DEFAULT NOW() | Last modification |
| created_by | UUID | FK → users.id | Registering admin |

### FACE_EMBEDDINGS

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| id | UUID | PK | Unique identifier |
| person_id | UUID | FK → persons.id ON DELETE CASCADE | Parent person |
| embedding | FLOAT8[] | NOT NULL | 512-dimensional FaceNet vector |
| embedding_model | VARCHAR(50) | DEFAULT 'facenet_v1' | Model version |
| image_path | VARCHAR(500) | NULL | Source image path |
| quality_score | FLOAT | NULL | Detection quality (0-1) |
| is_primary | BOOLEAN | DEFAULT FALSE | Primary embedding flag |
| created_at | TIMESTAMPTZ | DEFAULT NOW() | Creation time |

### GAIT_EMBEDDINGS

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| id | UUID | PK | Unique identifier |
| person_id | UUID | FK → persons.id ON DELETE CASCADE | Parent person |
| embedding | FLOAT8[] | NOT NULL | 256-dimensional gait vector |
| embedding_model | VARCHAR(50) | DEFAULT 'gaitset_v1' | Model version |
| video_path | VARCHAR(500) | NULL | Source video path |
| sequence_length | INTEGER | NULL | Number of frames used |
| quality_score | FLOAT | NULL | Extraction quality |
| is_primary | BOOLEAN | DEFAULT FALSE | Primary embedding flag |
| created_at | TIMESTAMPTZ | DEFAULT NOW() | Creation time |

### RECOGNITION_LOGS

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| id | UUID | PK | Unique identifier |
| person_id | UUID | FK → persons.id, NULL | Matched person (NULL = unknown) |
| recognition_type | VARCHAR(20) | CHECK(IN('face','gait','fusion')) | Modality used |
| face_confidence | FLOAT | NULL | Face match score (0-1) |
| gait_confidence | FLOAT | NULL | Gait match score (0-1) |
| fusion_confidence | FLOAT | NULL | Combined score (0-1) |
| is_identified | BOOLEAN | NOT NULL, DEFAULT FALSE | Identification result |
| camera_id | VARCHAR(50) | NOT NULL, DEFAULT 'cam_01' | Source camera |
| frame_path | VARCHAR(500) | NULL | Captured frame path |
| bounding_box | JSONB | NULL | Face/person bounding box |
| metadata | JSONB | NULL | Extra inference metadata |
| processing_time_ms | INTEGER | NULL | Inference latency |
| timestamp | TIMESTAMPTZ | DEFAULT NOW() | Recognition time |

### ALERTS

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| id | UUID | PK | Unique identifier |
| alert_type | VARCHAR(50) | CHECK(IN allowed types) | Alert category |
| severity | VARCHAR(20) | CHECK(IN('low','medium','high','critical')) | Alert priority |
| description | TEXT | NOT NULL | Human-readable description |
| recognition_log_id | UUID | FK → recognition_logs.id, NULL | Triggering event |
| camera_id | VARCHAR(50) | NULL | Alert source camera |
| is_resolved | BOOLEAN | DEFAULT FALSE | Resolution status |
| resolved_by | UUID | FK → users.id, NULL | Resolving operator |
| resolved_at | TIMESTAMPTZ | NULL | Resolution time |
| metadata | JSONB | NULL | Additional context |
| created_at | TIMESTAMPTZ | DEFAULT NOW() | Alert time |

---

## 3. Key Indexes

```sql
-- Performance-critical query indexes
CREATE INDEX idx_recognition_logs_timestamp   ON recognition_logs(timestamp DESC);
CREATE INDEX idx_recognition_logs_person_id   ON recognition_logs(person_id);
CREATE INDEX idx_recognition_logs_camera_id   ON recognition_logs(camera_id);
CREATE INDEX idx_recognition_logs_identified  ON recognition_logs(is_identified);
CREATE INDEX idx_alerts_created_at            ON alerts(created_at DESC);
CREATE INDEX idx_alerts_is_resolved           ON alerts(is_resolved);
CREATE INDEX idx_alerts_severity              ON alerts(severity);
CREATE INDEX idx_face_embeddings_person_id    ON face_embeddings(person_id);
CREATE INDEX idx_gait_embeddings_person_id    ON gait_embeddings(person_id);
CREATE INDEX idx_system_metrics_timestamp     ON system_metrics(timestamp DESC);
CREATE INDEX idx_system_metrics_name          ON system_metrics(metric_name);
```

---

## 4. Relationships Summary

| Relationship | Type | Cascade |
|--------------|------|---------|
| users → persons (created_by) | One-to-Many | SET NULL |
| persons → face_embeddings | One-to-Many | CASCADE DELETE |
| persons → gait_embeddings | One-to-Many | CASCADE DELETE |
| persons → recognition_logs | One-to-Many | SET NULL |
| cameras → recognition_logs | One-to-Many | SET NULL |
| recognition_logs → alerts | One-to-Many | SET NULL |
| users → alerts (resolved_by) | One-to-Many | SET NULL |
| users → training_jobs (started_by) | One-to-Many | SET NULL |
