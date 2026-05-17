-- =============================================================================
-- Migration 001: Initial Schema
-- Deep Learning Face and Gait Recognition System
-- Created: 2024-01-01
-- Description: Creates all base tables, indexes, views, and seed data.
-- =============================================================================

-- ---------------------------------------------------------------------------
-- Migration metadata table (creates itself first time)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS schema_migrations (
    version     VARCHAR(20) PRIMARY KEY,
    description TEXT        NOT NULL,
    applied_at  TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Guard: do not re-apply this migration
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM schema_migrations WHERE version = '001') THEN
        RAISE NOTICE 'Migration 001 already applied — skipping.';
        RETURN;
    END IF;
END $$;

-- ---------------------------------------------------------------------------
-- Extensions
-- ---------------------------------------------------------------------------
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- ---------------------------------------------------------------------------
-- Helper trigger function
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- ---------------------------------------------------------------------------
-- TABLE: users
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
    id                      UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    username                VARCHAR(50) UNIQUE NOT NULL,
    email                   VARCHAR(100) UNIQUE NOT NULL,
    hashed_password         VARCHAR(255) NOT NULL,
    role                    VARCHAR(20) NOT NULL DEFAULT 'operator'
                                        CHECK (role IN ('admin', 'operator', 'viewer')),
    is_active               BOOLEAN     NOT NULL DEFAULT TRUE,
    failed_login_attempts   INTEGER     NOT NULL DEFAULT 0,
    locked_until            TIMESTAMP WITH TIME ZONE,
    created_at              TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at              TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    last_login              TIMESTAMP WITH TIME ZONE
);

DROP TRIGGER IF EXISTS update_users_updated_at ON users;
CREATE TRIGGER update_users_updated_at
    BEFORE UPDATE ON users
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- ---------------------------------------------------------------------------
-- TABLE: cameras
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS cameras (
    id                  VARCHAR(50)  PRIMARY KEY,
    name                VARCHAR(100) NOT NULL,
    location            VARCHAR(200),
    stream_url          VARCHAR(500),
    resolution_width    INTEGER,
    resolution_height   INTEGER,
    fps                 INTEGER      DEFAULT 30,
    is_active           BOOLEAN      NOT NULL DEFAULT TRUE,
    config              JSONB,
    created_at          TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at          TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

DROP TRIGGER IF EXISTS update_cameras_updated_at ON cameras;
CREATE TRIGGER update_cameras_updated_at
    BEFORE UPDATE ON cameras
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- ---------------------------------------------------------------------------
-- TABLE: persons
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS persons (
    id              UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    name            VARCHAR(100) NOT NULL,
    employee_id     VARCHAR(50) UNIQUE,
    department      VARCHAR(100),
    role            VARCHAR(100),
    status          VARCHAR(20) NOT NULL DEFAULT 'active'
                                CHECK (status IN ('active', 'inactive', 'unknown')),
    photo_path      VARCHAR(500),
    notes           TEXT,
    metadata        JSONB,
    created_at      TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at      TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    created_by      UUID        REFERENCES users(id) ON DELETE SET NULL
);

DROP TRIGGER IF EXISTS update_persons_updated_at ON persons;
CREATE TRIGGER update_persons_updated_at
    BEFORE UPDATE ON persons
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- ---------------------------------------------------------------------------
-- TABLE: face_embeddings
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS face_embeddings (
    id              UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    person_id       UUID        NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    embedding       FLOAT8[]    NOT NULL,
    embedding_model VARCHAR(50) NOT NULL DEFAULT 'facenet_v1',
    image_path      VARCHAR(500),
    image_hash      VARCHAR(64),
    quality_score   FLOAT       CHECK (quality_score BETWEEN 0.0 AND 1.0),
    is_primary      BOOLEAN     NOT NULL DEFAULT FALSE,
    pose_angle_yaw  FLOAT,
    pose_angle_pitch FLOAT,
    lighting_score  FLOAT       CHECK (lighting_score BETWEEN 0.0 AND 1.0),
    created_at      TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- ---------------------------------------------------------------------------
-- TABLE: gait_embeddings
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS gait_embeddings (
    id              UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    person_id       UUID        NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    embedding       FLOAT8[]    NOT NULL,
    embedding_model VARCHAR(50) NOT NULL DEFAULT 'gaitset_v1',
    video_path      VARCHAR(500),
    sequence_length INTEGER,
    view_angle      INTEGER,
    quality_score   FLOAT       CHECK (quality_score BETWEEN 0.0 AND 1.0),
    is_primary      BOOLEAN     NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- ---------------------------------------------------------------------------
-- TABLE: recognition_logs
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS recognition_logs (
    id                      UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    person_id               UUID        REFERENCES persons(id) ON DELETE SET NULL,
    recognition_type        VARCHAR(20) NOT NULL
                                        CHECK (recognition_type IN ('face', 'gait', 'fusion')),
    face_confidence         FLOAT       CHECK (face_confidence BETWEEN 0.0 AND 1.0),
    gait_confidence         FLOAT       CHECK (gait_confidence BETWEEN 0.0 AND 1.0),
    fusion_confidence       FLOAT       CHECK (fusion_confidence BETWEEN 0.0 AND 1.0),
    face_embedding_id       UUID        REFERENCES face_embeddings(id) ON DELETE SET NULL,
    gait_embedding_id       UUID        REFERENCES gait_embeddings(id) ON DELETE SET NULL,
    is_identified           BOOLEAN     NOT NULL DEFAULT FALSE,
    camera_id               VARCHAR(50) NOT NULL DEFAULT 'cam_01'
                                        REFERENCES cameras(id) ON DELETE RESTRICT,
    frame_path              VARCHAR(500),
    bounding_box            JSONB,
    gait_silhouette_path    VARCHAR(500),
    metadata                JSONB,
    processing_time_ms      INTEGER,
    timestamp               TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- ---------------------------------------------------------------------------
-- TABLE: alerts
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS alerts (
    id                  UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    alert_type          VARCHAR(50) NOT NULL
                                    CHECK (alert_type IN (
                                        'unknown_person', 'intrusion',
                                        'suspicious_activity', 'system_error',
                                        'low_confidence', 'access_denied',
                                        'camera_offline'
                                    )),
    severity            VARCHAR(20) NOT NULL
                                    CHECK (severity IN ('low', 'medium', 'high', 'critical')),
    description         TEXT        NOT NULL,
    recognition_log_id  UUID        REFERENCES recognition_logs(id) ON DELETE SET NULL,
    camera_id           VARCHAR(50) REFERENCES cameras(id) ON DELETE SET NULL,
    is_resolved         BOOLEAN     NOT NULL DEFAULT FALSE,
    resolved_by         UUID        REFERENCES users(id) ON DELETE SET NULL,
    resolved_at         TIMESTAMP WITH TIME ZONE,
    resolution_notes    TEXT,
    notification_sent   BOOLEAN     NOT NULL DEFAULT FALSE,
    metadata            JSONB,
    created_at          TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- ---------------------------------------------------------------------------
-- TABLE: system_metrics
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS system_metrics (
    id            UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    metric_name   VARCHAR(100) NOT NULL,
    metric_value  FLOAT       NOT NULL,
    unit          VARCHAR(20),
    camera_id     VARCHAR(50) REFERENCES cameras(id) ON DELETE SET NULL,
    tags          JSONB,
    timestamp     TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- ---------------------------------------------------------------------------
-- TABLE: training_jobs
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS training_jobs (
    id                  UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    job_name            VARCHAR(100),
    job_type            VARCHAR(20) NOT NULL
                                    CHECK (job_type IN ('face', 'gait', 'fusion')),
    status              VARCHAR(20) NOT NULL DEFAULT 'pending'
                                    CHECK (status IN (
                                        'pending', 'running',
                                        'completed', 'failed', 'cancelled'
                                    )),
    started_by          UUID        REFERENCES users(id) ON DELETE SET NULL,
    dataset_path        VARCHAR(500),
    model_output_path   VARCHAR(500),
    base_model_path     VARCHAR(500),
    config              JSONB,
    metrics             JSONB,
    error_message       TEXT,
    logs                TEXT,
    epochs_completed    INTEGER     DEFAULT 0,
    total_epochs        INTEGER,
    started_at          TIMESTAMP WITH TIME ZONE,
    completed_at        TIMESTAMP WITH TIME ZONE,
    created_at          TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- ---------------------------------------------------------------------------
-- TABLE: audit_log
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS audit_log (
    id            UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id       UUID        REFERENCES users(id) ON DELETE SET NULL,
    action        VARCHAR(50) NOT NULL,
    resource_type VARCHAR(50) NOT NULL,
    resource_id   UUID,
    old_values    JSONB,
    new_values    JSONB,
    ip_address    INET,
    user_agent    TEXT,
    timestamp     TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- ---------------------------------------------------------------------------
-- TABLE: access_tokens
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS access_tokens (
    id          UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id     UUID        NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_hash  VARCHAR(64) NOT NULL UNIQUE,
    is_revoked  BOOLEAN     NOT NULL DEFAULT FALSE,
    expires_at  TIMESTAMP WITH TIME ZONE NOT NULL,
    created_at  TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    last_used_at TIMESTAMP WITH TIME ZONE
);

-- ---------------------------------------------------------------------------
-- INDEXES
-- ---------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_recognition_logs_timestamp      ON recognition_logs(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_recognition_logs_person_id      ON recognition_logs(person_id);
CREATE INDEX IF NOT EXISTS idx_recognition_logs_camera_id      ON recognition_logs(camera_id);
CREATE INDEX IF NOT EXISTS idx_recognition_logs_is_identified  ON recognition_logs(is_identified);
CREATE INDEX IF NOT EXISTS idx_recognition_logs_type_ts        ON recognition_logs(recognition_type, timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_alerts_created_at   ON alerts(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_alerts_is_resolved  ON alerts(is_resolved);
CREATE INDEX IF NOT EXISTS idx_alerts_severity     ON alerts(severity);
CREATE INDEX IF NOT EXISTS idx_alerts_camera_id    ON alerts(camera_id);

CREATE INDEX IF NOT EXISTS idx_face_embeddings_person_id   ON face_embeddings(person_id);
CREATE INDEX IF NOT EXISTS idx_face_embeddings_is_primary  ON face_embeddings(person_id, is_primary) WHERE is_primary = TRUE;

CREATE INDEX IF NOT EXISTS idx_gait_embeddings_person_id   ON gait_embeddings(person_id);
CREATE INDEX IF NOT EXISTS idx_gait_embeddings_is_primary  ON gait_embeddings(person_id, is_primary) WHERE is_primary = TRUE;

CREATE INDEX IF NOT EXISTS idx_system_metrics_timestamp  ON system_metrics(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_system_metrics_name       ON system_metrics(metric_name);
CREATE INDEX IF NOT EXISTS idx_system_metrics_name_ts    ON system_metrics(metric_name, timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_training_jobs_status     ON training_jobs(status);
CREATE INDEX IF NOT EXISTS idx_training_jobs_created_at ON training_jobs(created_at DESC);

CREATE INDEX IF NOT EXISTS idx_audit_log_user_id   ON audit_log(user_id);
CREATE INDEX IF NOT EXISTS idx_audit_log_timestamp ON audit_log(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_audit_log_resource  ON audit_log(resource_type, resource_id);

CREATE INDEX IF NOT EXISTS idx_access_tokens_user_id   ON access_tokens(user_id);
CREATE INDEX IF NOT EXISTS idx_access_tokens_expires   ON access_tokens(expires_at);
CREATE INDEX IF NOT EXISTS idx_persons_status          ON persons(status);
CREATE INDEX IF NOT EXISTS idx_persons_employee_id     ON persons(employee_id);

-- ---------------------------------------------------------------------------
-- VIEWS
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW v_recognition_summary AS
SELECT
    DATE_TRUNC('hour', rl.timestamp)                      AS hour,
    rl.camera_id,
    rl.recognition_type,
    COUNT(*)                                              AS total_events,
    COUNT(*) FILTER (WHERE rl.is_identified)              AS identified_count,
    COUNT(*) FILTER (WHERE NOT rl.is_identified)          AS unknown_count,
    ROUND(AVG(rl.fusion_confidence)::NUMERIC, 4)          AS avg_confidence,
    ROUND(AVG(rl.processing_time_ms)::NUMERIC, 2)         AS avg_latency_ms
FROM recognition_logs rl
GROUP BY 1, 2, 3;

CREATE OR REPLACE VIEW v_active_alerts AS
SELECT
    a.*,
    rl.timestamp  AS event_timestamp,
    p.name        AS person_name,
    p.employee_id AS person_employee_id
FROM alerts a
LEFT JOIN recognition_logs rl ON rl.id = a.recognition_log_id
LEFT JOIN persons p            ON p.id  = rl.person_id
WHERE a.is_resolved = FALSE
ORDER BY
    CASE a.severity
        WHEN 'critical' THEN 1
        WHEN 'high'     THEN 2
        WHEN 'medium'   THEN 3
        WHEN 'low'      THEN 4
    END,
    a.created_at DESC;

-- ---------------------------------------------------------------------------
-- SEED DATA
-- ---------------------------------------------------------------------------
INSERT INTO cameras (id, name, location, stream_url, resolution_width, resolution_height, fps)
VALUES
    ('cam_01', 'Main Entrance Camera', 'Building A - Main Door',   'http://localhost:8080/stream', 1920, 1080, 30),
    ('cam_02', 'Corridor Camera',      'Building A - Corridor',    'http://localhost:8081/stream', 1280, 720,  25),
    ('cam_03', 'Server Room Camera',   'Building B - Server Room', 'http://localhost:8082/stream', 1920, 1080, 30),
    ('cam_04', 'Parking Lot Camera',   'External - Parking Lot A', 'http://localhost:8083/stream', 1280, 720,  15)
ON CONFLICT (id) DO NOTHING;

-- Default admin (password: Admin@123, bcrypt cost 12)
INSERT INTO users (username, email, hashed_password, role)
VALUES (
    'admin',
    'admin@facerecog.ai',
    '$2b$12$LQv3c1yqBWVHxkd0LHAkCOYz6TtxMQJqhN8/LewY/WqmFG5AjKfHW',
    'admin'
)
ON CONFLICT (username) DO NOTHING;

-- ---------------------------------------------------------------------------
-- Record this migration
-- ---------------------------------------------------------------------------
INSERT INTO schema_migrations (version, description)
VALUES ('001', 'Initial schema: users, cameras, persons, embeddings, recognition_logs, alerts, metrics, training_jobs, audit_log, access_tokens')
ON CONFLICT (version) DO NOTHING;
