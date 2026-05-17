-- =============================================================================
-- Deep Learning Face and Gait Recognition System
-- PostgreSQL Database Schema
-- Version: 1.0.0
-- =============================================================================

-- ---------------------------------------------------------------------------
-- Extensions
-- ---------------------------------------------------------------------------
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pgcrypto";
-- pgvector extension for vector similarity search (install separately if needed)
-- CREATE EXTENSION IF NOT EXISTS "vector";

-- ---------------------------------------------------------------------------
-- ENUM-like check constraints are used inline for portability.
-- Helper function for auto-updating updated_at columns.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- =============================================================================
-- TABLE: users
-- Application users who operate the recognition system.
-- =============================================================================
CREATE TABLE IF NOT EXISTS users (
    id                UUID            PRIMARY KEY DEFAULT uuid_generate_v4(),
    username          VARCHAR(50)     UNIQUE NOT NULL,
    email             VARCHAR(100)    UNIQUE NOT NULL,
    hashed_password   VARCHAR(255)    NOT NULL,
    role              VARCHAR(20)     NOT NULL DEFAULT 'operator'
                                      CHECK (role IN ('admin', 'operator', 'viewer')),
    is_active         BOOLEAN         NOT NULL DEFAULT TRUE,
    failed_login_attempts INTEGER     NOT NULL DEFAULT 0,
    locked_until      TIMESTAMP WITH TIME ZONE,
    created_at        TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at        TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    last_login        TIMESTAMP WITH TIME ZONE
);

CREATE TRIGGER update_users_updated_at
    BEFORE UPDATE ON users
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

COMMENT ON TABLE users IS 'Application users with role-based access control';
COMMENT ON COLUMN users.role IS 'admin: full access; operator: manage persons & view logs; viewer: read-only';
COMMENT ON COLUMN users.hashed_password IS 'bcrypt hash with cost factor 12';

-- =============================================================================
-- TABLE: cameras
-- Physical or virtual cameras registered in the system.
-- =============================================================================
CREATE TABLE IF NOT EXISTS cameras (
    id                VARCHAR(50)     PRIMARY KEY,
    name              VARCHAR(100)    NOT NULL,
    location          VARCHAR(200),
    stream_url        VARCHAR(500),
    resolution_width  INTEGER,
    resolution_height INTEGER,
    fps               INTEGER         DEFAULT 30,
    is_active         BOOLEAN         NOT NULL DEFAULT TRUE,
    config            JSONB,
    created_at        TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at        TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE TRIGGER update_cameras_updated_at
    BEFORE UPDATE ON cameras
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

COMMENT ON TABLE cameras IS 'Registered camera devices / video streams';
COMMENT ON COLUMN cameras.config IS 'Arbitrary per-camera configuration (brightness, contrast, etc.)';

-- =============================================================================
-- TABLE: persons
-- Enrolled individuals whose biometric profiles are stored.
-- =============================================================================
CREATE TABLE IF NOT EXISTS persons (
    id                UUID            PRIMARY KEY DEFAULT uuid_generate_v4(),
    name              VARCHAR(100)    NOT NULL,
    employee_id       VARCHAR(50)     UNIQUE,
    department        VARCHAR(100),
    role              VARCHAR(100),
    status            VARCHAR(20)     NOT NULL DEFAULT 'active'
                                      CHECK (status IN ('active', 'inactive', 'unknown')),
    photo_path        VARCHAR(500),
    notes             TEXT,
    metadata          JSONB,
    created_at        TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at        TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    created_by        UUID            REFERENCES users(id) ON DELETE SET NULL
);

CREATE TRIGGER update_persons_updated_at
    BEFORE UPDATE ON persons
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

COMMENT ON TABLE persons IS 'Enrolled individuals with biometric profiles';
COMMENT ON COLUMN persons.status IS 'active: regular access; inactive: access revoked; unknown: unverified';

-- =============================================================================
-- TABLE: face_embeddings
-- FaceNet 512-dimensional feature vectors for enrolled persons.
-- =============================================================================
CREATE TABLE IF NOT EXISTS face_embeddings (
    id                UUID            PRIMARY KEY DEFAULT uuid_generate_v4(),
    person_id         UUID            NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    embedding         FLOAT8[]        NOT NULL,   -- 512-dim FaceNet embedding vector
    embedding_model   VARCHAR(50)     NOT NULL DEFAULT 'facenet_v1',
    image_path        VARCHAR(500),
    image_hash        VARCHAR(64),               -- SHA-256 of source image
    quality_score     FLOAT           CHECK (quality_score BETWEEN 0.0 AND 1.0),
    is_primary        BOOLEAN         NOT NULL DEFAULT FALSE,
    pose_angle_yaw    FLOAT,                     -- degrees, 0 = frontal
    pose_angle_pitch  FLOAT,
    lighting_score    FLOAT           CHECK (lighting_score BETWEEN 0.0 AND 1.0),
    created_at        TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

COMMENT ON TABLE face_embeddings IS '512-dim FaceNet embeddings per enrolled person';
COMMENT ON COLUMN face_embeddings.embedding IS '512-element float8 array from FaceNet InceptionResNetV1';
COMMENT ON COLUMN face_embeddings.is_primary IS 'The canonical embedding used for fast lookup';

-- =============================================================================
-- TABLE: gait_embeddings
-- GaitSet 256-dimensional temporal gait feature vectors.
-- =============================================================================
CREATE TABLE IF NOT EXISTS gait_embeddings (
    id                UUID            PRIMARY KEY DEFAULT uuid_generate_v4(),
    person_id         UUID            NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    embedding         FLOAT8[]        NOT NULL,   -- 256-dim GaitSet embedding vector
    embedding_model   VARCHAR(50)     NOT NULL DEFAULT 'gaitset_v1',
    video_path        VARCHAR(500),
    sequence_length   INTEGER,                    -- number of frames in sequence
    view_angle        INTEGER,                    -- camera angle in degrees (0, 18, 36, ...)
    quality_score     FLOAT           CHECK (quality_score BETWEEN 0.0 AND 1.0),
    is_primary        BOOLEAN         NOT NULL DEFAULT FALSE,
    created_at        TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

COMMENT ON TABLE gait_embeddings IS '256-dim GaitSet embeddings per enrolled person';
COMMENT ON COLUMN gait_embeddings.view_angle IS 'Camera view angle; CASIA-B uses 0,18,36,...,180 degrees';

-- =============================================================================
-- TABLE: recognition_logs
-- Every recognition event generated by the system.
-- =============================================================================
CREATE TABLE IF NOT EXISTS recognition_logs (
    id                  UUID            PRIMARY KEY DEFAULT uuid_generate_v4(),
    person_id           UUID            REFERENCES persons(id) ON DELETE SET NULL,
    recognition_type    VARCHAR(20)     NOT NULL
                                        CHECK (recognition_type IN ('face', 'gait', 'fusion')),
    face_confidence     FLOAT           CHECK (face_confidence BETWEEN 0.0 AND 1.0),
    gait_confidence     FLOAT           CHECK (gait_confidence BETWEEN 0.0 AND 1.0),
    fusion_confidence   FLOAT           CHECK (fusion_confidence BETWEEN 0.0 AND 1.0),
    face_embedding_id   UUID            REFERENCES face_embeddings(id) ON DELETE SET NULL,
    gait_embedding_id   UUID            REFERENCES gait_embeddings(id) ON DELETE SET NULL,
    is_identified       BOOLEAN         NOT NULL DEFAULT FALSE,
    camera_id           VARCHAR(50)     NOT NULL DEFAULT 'cam_01'
                                        REFERENCES cameras(id) ON DELETE RESTRICT,
    frame_path          VARCHAR(500),
    bounding_box        JSONB,          -- {"x":0,"y":0,"width":100,"height":100}
    gait_silhouette_path VARCHAR(500),
    metadata            JSONB,
    processing_time_ms  INTEGER,
    timestamp           TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

COMMENT ON TABLE recognition_logs IS 'Immutable audit log of all recognition events';
COMMENT ON COLUMN recognition_logs.bounding_box IS 'Pixel coordinates of detected face/body in frame';
COMMENT ON COLUMN recognition_logs.processing_time_ms IS 'End-to-end pipeline latency in milliseconds';

-- =============================================================================
-- TABLE: alerts
-- Security and system alerts triggered by recognition events or anomalies.
-- =============================================================================
CREATE TABLE IF NOT EXISTS alerts (
    id                  UUID            PRIMARY KEY DEFAULT uuid_generate_v4(),
    alert_type          VARCHAR(50)     NOT NULL
                                        CHECK (alert_type IN (
                                            'unknown_person',
                                            'intrusion',
                                            'suspicious_activity',
                                            'system_error',
                                            'low_confidence',
                                            'access_denied',
                                            'camera_offline'
                                        )),
    severity            VARCHAR(20)     NOT NULL
                                        CHECK (severity IN ('low', 'medium', 'high', 'critical')),
    description         TEXT            NOT NULL,
    recognition_log_id  UUID            REFERENCES recognition_logs(id) ON DELETE SET NULL,
    camera_id           VARCHAR(50)     REFERENCES cameras(id) ON DELETE SET NULL,
    is_resolved         BOOLEAN         NOT NULL DEFAULT FALSE,
    resolved_by         UUID            REFERENCES users(id) ON DELETE SET NULL,
    resolved_at         TIMESTAMP WITH TIME ZONE,
    resolution_notes    TEXT,
    notification_sent   BOOLEAN         NOT NULL DEFAULT FALSE,
    metadata            JSONB,
    created_at          TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

COMMENT ON TABLE alerts IS 'Security and system alert records';
COMMENT ON COLUMN alerts.severity IS 'critical: immediate action; high: urgent; medium: review soon; low: informational';

-- =============================================================================
-- TABLE: system_metrics
-- Time-series performance and health metrics for the recognition pipeline.
-- =============================================================================
CREATE TABLE IF NOT EXISTS system_metrics (
    id            UUID            PRIMARY KEY DEFAULT uuid_generate_v4(),
    metric_name   VARCHAR(100)    NOT NULL,
    metric_value  FLOAT           NOT NULL,
    unit          VARCHAR(20),
    camera_id     VARCHAR(50)     REFERENCES cameras(id) ON DELETE SET NULL,
    tags          JSONB,          -- additional key-value labels
    timestamp     TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

COMMENT ON TABLE system_metrics IS 'Time-series metrics: CPU, GPU, FPS, inference latency, accuracy, etc.';

-- =============================================================================
-- TABLE: training_jobs
-- Records of model training/fine-tuning runs.
-- =============================================================================
CREATE TABLE IF NOT EXISTS training_jobs (
    id                  UUID            PRIMARY KEY DEFAULT uuid_generate_v4(),
    job_name            VARCHAR(100),
    job_type            VARCHAR(20)     NOT NULL
                                        CHECK (job_type IN ('face', 'gait', 'fusion')),
    status              VARCHAR(20)     NOT NULL DEFAULT 'pending'
                                        CHECK (status IN (
                                            'pending', 'running',
                                            'completed', 'failed', 'cancelled'
                                        )),
    started_by          UUID            REFERENCES users(id) ON DELETE SET NULL,
    dataset_path        VARCHAR(500),
    model_output_path   VARCHAR(500),
    base_model_path     VARCHAR(500),
    config              JSONB,          -- hyperparameters, augmentation settings
    metrics             JSONB,          -- final accuracy, loss, FAR, FRR, EER
    error_message       TEXT,
    logs                TEXT,
    epochs_completed    INTEGER         DEFAULT 0,
    total_epochs        INTEGER,
    started_at          TIMESTAMP WITH TIME ZONE,
    completed_at        TIMESTAMP WITH TIME ZONE,
    created_at          TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

COMMENT ON TABLE training_jobs IS 'Model training job records with configuration and results';

-- =============================================================================
-- TABLE: audit_log
-- Immutable record of all data-modifying actions for compliance.
-- =============================================================================
CREATE TABLE IF NOT EXISTS audit_log (
    id            UUID            PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id       UUID            REFERENCES users(id) ON DELETE SET NULL,
    action        VARCHAR(50)     NOT NULL,  -- CREATE, UPDATE, DELETE, LOGIN, etc.
    resource_type VARCHAR(50)     NOT NULL,  -- persons, users, training_jobs, etc.
    resource_id   UUID,
    old_values    JSONB,
    new_values    JSONB,
    ip_address    INET,
    user_agent    TEXT,
    timestamp     TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

COMMENT ON TABLE audit_log IS 'Immutable compliance and security audit trail';

-- =============================================================================
-- TABLE: access_tokens
-- Revocable JWT refresh tokens for session management.
-- =============================================================================
CREATE TABLE IF NOT EXISTS access_tokens (
    id            UUID            PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id       UUID            NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_hash    VARCHAR(64)     NOT NULL UNIQUE, -- SHA-256 of refresh token
    is_revoked    BOOLEAN         NOT NULL DEFAULT FALSE,
    expires_at    TIMESTAMP WITH TIME ZONE NOT NULL,
    created_at    TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    last_used_at  TIMESTAMP WITH TIME ZONE
);

COMMENT ON TABLE access_tokens IS 'Refresh token store for JWT session management';

-- =============================================================================
-- INDEXES
-- =============================================================================

-- recognition_logs
CREATE INDEX IF NOT EXISTS idx_recognition_logs_timestamp
    ON recognition_logs(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_recognition_logs_person_id
    ON recognition_logs(person_id);
CREATE INDEX IF NOT EXISTS idx_recognition_logs_camera_id
    ON recognition_logs(camera_id);
CREATE INDEX IF NOT EXISTS idx_recognition_logs_is_identified
    ON recognition_logs(is_identified);
CREATE INDEX IF NOT EXISTS idx_recognition_logs_type_ts
    ON recognition_logs(recognition_type, timestamp DESC);

-- alerts
CREATE INDEX IF NOT EXISTS idx_alerts_created_at
    ON alerts(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_alerts_is_resolved
    ON alerts(is_resolved);
CREATE INDEX IF NOT EXISTS idx_alerts_severity
    ON alerts(severity);
CREATE INDEX IF NOT EXISTS idx_alerts_camera_id
    ON alerts(camera_id);

-- face_embeddings
CREATE INDEX IF NOT EXISTS idx_face_embeddings_person_id
    ON face_embeddings(person_id);
CREATE INDEX IF NOT EXISTS idx_face_embeddings_is_primary
    ON face_embeddings(person_id, is_primary) WHERE is_primary = TRUE;

-- gait_embeddings
CREATE INDEX IF NOT EXISTS idx_gait_embeddings_person_id
    ON gait_embeddings(person_id);
CREATE INDEX IF NOT EXISTS idx_gait_embeddings_is_primary
    ON gait_embeddings(person_id, is_primary) WHERE is_primary = TRUE;

-- system_metrics
CREATE INDEX IF NOT EXISTS idx_system_metrics_timestamp
    ON system_metrics(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_system_metrics_name
    ON system_metrics(metric_name);
CREATE INDEX IF NOT EXISTS idx_system_metrics_name_ts
    ON system_metrics(metric_name, timestamp DESC);

-- training_jobs
CREATE INDEX IF NOT EXISTS idx_training_jobs_status
    ON training_jobs(status);
CREATE INDEX IF NOT EXISTS idx_training_jobs_created_at
    ON training_jobs(created_at DESC);

-- audit_log
CREATE INDEX IF NOT EXISTS idx_audit_log_user_id
    ON audit_log(user_id);
CREATE INDEX IF NOT EXISTS idx_audit_log_timestamp
    ON audit_log(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_audit_log_resource
    ON audit_log(resource_type, resource_id);

-- access_tokens
CREATE INDEX IF NOT EXISTS idx_access_tokens_user_id
    ON access_tokens(user_id);
CREATE INDEX IF NOT EXISTS idx_access_tokens_expires_at
    ON access_tokens(expires_at);

-- persons
CREATE INDEX IF NOT EXISTS idx_persons_status
    ON persons(status);
CREATE INDEX IF NOT EXISTS idx_persons_employee_id
    ON persons(employee_id);

-- =============================================================================
-- VIEWS
-- =============================================================================

CREATE OR REPLACE VIEW v_recognition_summary AS
SELECT
    DATE_TRUNC('hour', rl.timestamp)    AS hour,
    rl.camera_id,
    rl.recognition_type,
    COUNT(*)                            AS total_events,
    COUNT(*) FILTER (WHERE rl.is_identified)  AS identified_count,
    COUNT(*) FILTER (WHERE NOT rl.is_identified) AS unknown_count,
    AVG(rl.fusion_confidence)           AS avg_confidence,
    AVG(rl.processing_time_ms)          AS avg_latency_ms
FROM recognition_logs rl
GROUP BY 1, 2, 3;

COMMENT ON VIEW v_recognition_summary IS 'Hourly recognition statistics per camera and type';

CREATE OR REPLACE VIEW v_active_alerts AS
SELECT
    a.*,
    rl.camera_id        AS log_camera_id,
    rl.timestamp        AS event_timestamp,
    p.name              AS person_name
FROM alerts a
LEFT JOIN recognition_logs rl ON rl.id = a.recognition_log_id
LEFT JOIN persons p ON p.id = rl.person_id
WHERE a.is_resolved = FALSE
ORDER BY
    CASE a.severity
        WHEN 'critical' THEN 1
        WHEN 'high'     THEN 2
        WHEN 'medium'   THEN 3
        WHEN 'low'      THEN 4
    END,
    a.created_at DESC;

COMMENT ON VIEW v_active_alerts IS 'Unresolved alerts ordered by severity then creation time';

-- =============================================================================
-- SEED DATA
-- =============================================================================

-- Default cameras
INSERT INTO cameras (id, name, location, stream_url, resolution_width, resolution_height, fps)
VALUES
    ('cam_01', 'Main Entrance Camera',  'Building A - Main Door',      'http://localhost:8080/stream', 1920, 1080, 30),
    ('cam_02', 'Corridor Camera',       'Building A - Corridor',       'http://localhost:8081/stream', 1280, 720,  25),
    ('cam_03', 'Server Room Camera',    'Building B - Server Room',    'http://localhost:8082/stream', 1920, 1080, 30),
    ('cam_04', 'Parking Lot Camera',    'External - Parking Lot A',    'http://localhost:8083/stream', 1280, 720,  15)
ON CONFLICT (id) DO NOTHING;

-- Default admin user  (password: Admin@123  — bcrypt cost 12)
INSERT INTO users (username, email, hashed_password, role)
VALUES (
    'admin',
    'admin@facerecog.ai',
    '$2b$12$LQv3c1yqBWVHxkd0LHAkCOYz6TtxMQJqhN8/LewY/WqmFG5AjKfHW',
    'admin'
)
ON CONFLICT (username) DO NOTHING;
