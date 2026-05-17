-- =============================================================================
-- Deep Learning Face and Gait Recognition System
-- Development Seed Data
-- =============================================================================
-- This file populates the database with realistic sample data for development,
-- testing, and demonstration purposes.
-- Run AFTER schema.sql (or migration 001) has been applied.
-- WARNING: Do NOT run in production.
-- =============================================================================

-- ---------------------------------------------------------------------------
-- Truncate in dependency-safe order (disable FK checks temporarily)
-- ---------------------------------------------------------------------------
SET session_replication_role = replica;

TRUNCATE TABLE audit_log          CASCADE;
TRUNCATE TABLE access_tokens      CASCADE;
TRUNCATE TABLE system_metrics     CASCADE;
TRUNCATE TABLE training_jobs      CASCADE;
TRUNCATE TABLE alerts             CASCADE;
TRUNCATE TABLE recognition_logs   CASCADE;
TRUNCATE TABLE gait_embeddings    CASCADE;
TRUNCATE TABLE face_embeddings    CASCADE;
TRUNCATE TABLE persons            CASCADE;
TRUNCATE TABLE users              CASCADE;
TRUNCATE TABLE cameras            CASCADE;

SET session_replication_role = DEFAULT;

-- ---------------------------------------------------------------------------
-- CAMERAS
-- ---------------------------------------------------------------------------
INSERT INTO cameras (id, name, location, stream_url, resolution_width, resolution_height, fps, is_active, config)
VALUES
    ('cam_01', 'Main Entrance Camera',  'Building A - Main Door',   'http://localhost:8080/stream', 1920, 1080, 30, TRUE,
        '{"night_vision": true, "motion_detection": true, "angle_deg": 15}'),
    ('cam_02', 'Corridor Camera',       'Building A - Corridor',    'http://localhost:8081/stream', 1280, 720,  25, TRUE,
        '{"night_vision": false, "motion_detection": true, "angle_deg": 0}'),
    ('cam_03', 'Server Room Camera',    'Building B - Server Room', 'http://localhost:8082/stream', 1920, 1080, 30, TRUE,
        '{"night_vision": true, "motion_detection": true, "angle_deg": 30}'),
    ('cam_04', 'Parking Lot Camera',    'External - Parking Lot A', 'http://localhost:8083/stream', 1280, 720,  15, TRUE,
        '{"night_vision": true, "motion_detection": false, "angle_deg": 45}'),
    ('cam_05', 'Lab Entrance Camera',   'Building C - ML Lab',      'http://localhost:8084/stream', 1920, 1080, 30, FALSE,
        '{"night_vision": false, "motion_detection": true, "angle_deg": 0}');

-- ---------------------------------------------------------------------------
-- USERS  (3 users with different roles)
-- Passwords (bcrypt cost 12):
--   admin   -> Admin@123
--   jsmith  -> Operator@456
--   rviewer -> Viewer@789
-- ---------------------------------------------------------------------------
INSERT INTO users (id, username, email, hashed_password, role, is_active, created_at)
VALUES
    (
        'a1b2c3d4-0001-0001-0001-000000000001',
        'admin',
        'admin@facerecog.ai',
        '$2b$12$LQv3c1yqBWVHxkd0LHAkCOYz6TtxMQJqhN8/LewY/WqmFG5AjKfHW',
        'admin',
        TRUE,
        NOW() - INTERVAL '90 days'
    ),
    (
        'a1b2c3d4-0002-0002-0002-000000000002',
        'jsmith',
        'john.smith@facerecog.ai',
        '$2b$12$KXe4qn3N5LvGg1yLWH7RFuZVHvtjb9N0CsxUQPNm1O3OX7DJWK8zW',
        'operator',
        TRUE,
        NOW() - INTERVAL '60 days'
    ),
    (
        'a1b2c3d4-0003-0003-0003-000000000003',
        'rviewer',
        'review.user@facerecog.ai',
        '$2b$12$MYz5ro4P6MwHh2zMXI8SGewWIwumc0O4DtyCRQOn2P4QY8EKLM9aX',
        'viewer',
        TRUE,
        NOW() - INTERVAL '30 days'
    );

-- ---------------------------------------------------------------------------
-- PERSONS  (5 enrolled individuals)
-- ---------------------------------------------------------------------------
INSERT INTO persons (id, name, employee_id, department, role, status, photo_path, notes, created_by, created_at)
VALUES
    (
        'b1c2d3e4-0001-0001-0001-100000000001',
        'Alice Johnson',
        'EMP-001',
        'Engineering',
        'Senior ML Engineer',
        'active',
        'uploads/persons/alice_johnson/profile.jpg',
        'Lead engineer for the recognition pipeline. Full building access.',
        'a1b2c3d4-0001-0001-0001-000000000001',
        NOW() - INTERVAL '80 days'
    ),
    (
        'b1c2d3e4-0002-0002-0002-100000000002',
        'Bob Martinez',
        'EMP-002',
        'Security',
        'Security Officer',
        'active',
        'uploads/persons/bob_martinez/profile.jpg',
        'On-site security. Access limited to security zones.',
        'a1b2c3d4-0001-0001-0001-000000000001',
        NOW() - INTERVAL '75 days'
    ),
    (
        'b1c2d3e4-0003-0003-0003-100000000003',
        'Carol Singh',
        'EMP-003',
        'Research',
        'Research Scientist',
        'active',
        'uploads/persons/carol_singh/profile.jpg',
        'Visiting researcher. Lab access only.',
        'a1b2c3d4-0002-0002-0002-000000000002',
        NOW() - INTERVAL '45 days'
    ),
    (
        'b1c2d3e4-0004-0004-0004-100000000004',
        'David Kim',
        'EMP-004',
        'Administration',
        'IT Administrator',
        'inactive',
        'uploads/persons/david_kim/profile.jpg',
        'Currently on extended leave. Access suspended.',
        'a1b2c3d4-0001-0001-0001-000000000001',
        NOW() - INTERVAL '120 days'
    ),
    (
        'b1c2d3e4-0005-0005-0005-100000000005',
        'Eva Chen',
        'EMP-005',
        'Engineering',
        'DevOps Engineer',
        'active',
        'uploads/persons/eva_chen/profile.jpg',
        'DevOps lead. Server room and main building access.',
        'a1b2c3d4-0002-0002-0002-000000000002',
        NOW() - INTERVAL '20 days'
    );

-- ---------------------------------------------------------------------------
-- FACE EMBEDDINGS
-- (Abbreviated arrays for seed; real embeddings are 512 floats.)
-- ---------------------------------------------------------------------------
DO $$
DECLARE
    v_alice  UUID := 'b1c2d3e4-0001-0001-0001-100000000001';
    v_bob    UUID := 'b1c2d3e4-0002-0002-0002-100000000002';
    v_carol  UUID := 'b1c2d3e4-0003-0003-0003-100000000003';
    v_eva    UUID := 'b1c2d3e4-0005-0005-0005-100000000005';

    -- Generates a pseudo-random 512-element float8 array seeded by person
    FUNCTION make_embedding(seed FLOAT, dims INT DEFAULT 512) RETURNS FLOAT8[] AS $f$
    DECLARE
        arr FLOAT8[] := '{}';
        i   INT;
        v   FLOAT8;
    BEGIN
        FOR i IN 1..dims LOOP
            v := SIN(seed * i * 0.01) * 0.8 + COS(seed * i * 0.013) * 0.2;
            arr := arr || v;
        END LOOP;
        RETURN arr;
    END;
    $f$ LANGUAGE plpgsql;
BEGIN
    -- Alice: 2 embeddings (frontal + slight angle)
    INSERT INTO face_embeddings (person_id, embedding, embedding_model, image_path, quality_score, is_primary, pose_angle_yaw)
    VALUES
        (v_alice, make_embedding(1.0),   'facenet_v1', 'uploads/persons/alice_johnson/face_01.jpg', 0.97, TRUE,   0.0),
        (v_alice, make_embedding(1.05),  'facenet_v1', 'uploads/persons/alice_johnson/face_02.jpg', 0.89, FALSE, 15.0);

    -- Bob: 1 embedding
    INSERT INTO face_embeddings (person_id, embedding, embedding_model, image_path, quality_score, is_primary, pose_angle_yaw)
    VALUES
        (v_bob, make_embedding(2.0), 'facenet_v1', 'uploads/persons/bob_martinez/face_01.jpg', 0.93, TRUE, 0.0);

    -- Carol: 2 embeddings
    INSERT INTO face_embeddings (person_id, embedding, embedding_model, image_path, quality_score, is_primary)
    VALUES
        (v_carol, make_embedding(3.0),  'facenet_v1', 'uploads/persons/carol_singh/face_01.jpg', 0.91, TRUE),
        (v_carol, make_embedding(3.05), 'facenet_v1', 'uploads/persons/carol_singh/face_02.jpg', 0.85, FALSE);

    -- Eva: 1 embedding
    INSERT INTO face_embeddings (person_id, embedding, embedding_model, image_path, quality_score, is_primary)
    VALUES
        (v_eva, make_embedding(5.0), 'facenet_v1', 'uploads/persons/eva_chen/face_01.jpg', 0.95, TRUE);
END $$;

-- ---------------------------------------------------------------------------
-- GAIT EMBEDDINGS  (256-dim)
-- ---------------------------------------------------------------------------
DO $$
DECLARE
    v_alice UUID := 'b1c2d3e4-0001-0001-0001-100000000001';
    v_bob   UUID := 'b1c2d3e4-0002-0002-0002-100000000002';
    v_carol UUID := 'b1c2d3e4-0003-0003-0003-100000000003';
    v_eva   UUID := 'b1c2d3e4-0005-0005-0005-100000000005';

    FUNCTION make_gait(seed FLOAT, dims INT DEFAULT 256) RETURNS FLOAT8[] AS $f$
    DECLARE
        arr FLOAT8[] := '{}';
        i   INT;
    BEGIN
        FOR i IN 1..dims LOOP
            arr := arr || (SIN(seed * i * 0.02) * 0.9 + COS(seed * i * 0.017) * 0.1);
        END LOOP;
        RETURN arr;
    END;
    $f$ LANGUAGE plpgsql;
BEGIN
    INSERT INTO gait_embeddings (person_id, embedding, embedding_model, video_path, sequence_length, view_angle, quality_score, is_primary)
    VALUES
        (v_alice, make_gait(1.0), 'gaitset_v1', 'uploads/persons/alice_johnson/gait_01.avi', 30, 90, 0.88, TRUE),
        (v_bob,   make_gait(2.0), 'gaitset_v1', 'uploads/persons/bob_martinez/gait_01.avi',  28, 90, 0.82, TRUE),
        (v_carol, make_gait(3.0), 'gaitset_v1', 'uploads/persons/carol_singh/gait_01.avi',   32, 90, 0.79, TRUE),
        (v_eva,   make_gait(5.0), 'gaitset_v1', 'uploads/persons/eva_chen/gait_01.avi',      30, 90, 0.91, TRUE);
END $$;

-- ---------------------------------------------------------------------------
-- RECOGNITION LOGS  (20 sample events over the past 7 days)
-- ---------------------------------------------------------------------------
DO $$
DECLARE
    v_alice UUID := 'b1c2d3e4-0001-0001-0001-100000000001';
    v_bob   UUID := 'b1c2d3e4-0002-0002-0002-100000000002';
    v_carol UUID := 'b1c2d3e4-0003-0003-0003-100000000003';
    v_eva   UUID := 'b1c2d3e4-0005-0005-0005-100000000005';

    r_01 UUID; r_02 UUID; r_03 UUID; r_04 UUID; r_05 UUID;
    r_06 UUID; r_07 UUID; r_08 UUID; r_09 UUID; r_10 UUID;
    r_11 UUID; r_12 UUID; r_13 UUID; r_14 UUID; r_15 UUID;
    r_16 UUID; r_17 UUID; r_18 UUID; r_19 UUID; r_20 UUID;
BEGIN
    -- Day 7 ago: Alice enters main entrance (identified)
    INSERT INTO recognition_logs
        (id, person_id, recognition_type, face_confidence, gait_confidence, fusion_confidence,
         is_identified, camera_id, processing_time_ms, timestamp)
    VALUES (uuid_generate_v4(), v_alice, 'fusion', 0.982, 0.891, 0.961, TRUE, 'cam_01', 87, NOW() - INTERVAL '7 days 08:15:00')
    RETURNING id INTO r_01;

    -- Day 7 ago: Bob patrols corridor
    INSERT INTO recognition_logs
        (id, person_id, recognition_type, face_confidence, gait_confidence, fusion_confidence,
         is_identified, camera_id, processing_time_ms, timestamp)
    VALUES (uuid_generate_v4(), v_bob, 'fusion', 0.941, 0.876, 0.932, TRUE, 'cam_02', 91, NOW() - INTERVAL '7 days 09:30:00')
    RETURNING id INTO r_02;

    -- Day 6: Unknown person at main entrance (NOT identified -> alert)
    INSERT INTO recognition_logs
        (id, person_id, recognition_type, face_confidence, gait_confidence, fusion_confidence,
         is_identified, camera_id, processing_time_ms, metadata, timestamp)
    VALUES (uuid_generate_v4(), NULL, 'fusion', 0.41, 0.38, 0.39, FALSE, 'cam_01', 105,
        '{"reason": "confidence_below_threshold"}',
        NOW() - INTERVAL '6 days 14:22:00')
    RETURNING id INTO r_03;

    -- Day 6: Carol in corridor
    INSERT INTO recognition_logs
        (id, person_id, recognition_type, face_confidence, gait_confidence, fusion_confidence,
         is_identified, camera_id, processing_time_ms, timestamp)
    VALUES (uuid_generate_v4(), v_carol, 'face', 0.963, NULL, NULL, TRUE, 'cam_02', 64, NOW() - INTERVAL '6 days 15:00:00')
    RETURNING id INTO r_04;

    -- Day 5: Eva enters server room
    INSERT INTO recognition_logs
        (id, person_id, recognition_type, face_confidence, gait_confidence, fusion_confidence,
         is_identified, camera_id, processing_time_ms, timestamp)
    VALUES (uuid_generate_v4(), v_eva, 'fusion', 0.971, 0.923, 0.958, TRUE, 'cam_03', 79, NOW() - INTERVAL '5 days 11:05:00')
    RETURNING id INTO r_05;

    -- Day 5: Low-confidence detection in parking lot
    INSERT INTO recognition_logs
        (id, person_id, recognition_type, face_confidence, gait_confidence, fusion_confidence,
         is_identified, camera_id, processing_time_ms, timestamp)
    VALUES (uuid_generate_v4(), NULL, 'gait', NULL, 0.52, NULL, FALSE, 'cam_04', 130,
        NOW() - INTERVAL '5 days 22:45:00')
    RETURNING id INTO r_06;

    -- Day 4: Alice re-enters
    INSERT INTO recognition_logs
        (id, person_id, recognition_type, face_confidence, gait_confidence, fusion_confidence,
         is_identified, camera_id, processing_time_ms, timestamp)
    VALUES (uuid_generate_v4(), v_alice, 'fusion', 0.978, 0.907, 0.967, TRUE, 'cam_01', 82, NOW() - INTERVAL '4 days 08:02:00')
    RETURNING id INTO r_07;

    -- Day 4: Suspected intrusion - unknown + cam_03
    INSERT INTO recognition_logs
        (id, person_id, recognition_type, face_confidence, gait_confidence, fusion_confidence,
         is_identified, camera_id, processing_time_ms, metadata, timestamp)
    VALUES (uuid_generate_v4(), NULL, 'fusion', 0.33, 0.29, 0.31, FALSE, 'cam_03', 98,
        '{"reason": "confidence_below_threshold", "flags": ["unusual_hour", "restricted_area"]}',
        NOW() - INTERVAL '4 days 02:17:00')
    RETURNING id INTO r_08;

    -- Day 3: Bob corridor
    INSERT INTO recognition_logs
        (id, person_id, recognition_type, face_confidence, gait_confidence, fusion_confidence,
         is_identified, camera_id, processing_time_ms, timestamp)
    VALUES (uuid_generate_v4(), v_bob, 'fusion', 0.955, 0.869, 0.928, TRUE, 'cam_02', 88, NOW() - INTERVAL '3 days 13:40:00')
    RETURNING id INTO r_09;

    -- Day 3: Carol again
    INSERT INTO recognition_logs
        (id, person_id, recognition_type, face_confidence, gait_confidence, fusion_confidence,
         is_identified, camera_id, processing_time_ms, timestamp)
    VALUES (uuid_generate_v4(), v_carol, 'fusion', 0.949, 0.815, 0.912, TRUE, 'cam_01', 93, NOW() - INTERVAL '3 days 09:55:00')
    RETURNING id INTO r_10;

    -- Day 2: Eva server room again
    INSERT INTO recognition_logs
        (id, person_id, recognition_type, face_confidence, gait_confidence, fusion_confidence,
         is_identified, camera_id, processing_time_ms, timestamp)
    VALUES (uuid_generate_v4(), v_eva, 'fusion', 0.984, 0.941, 0.976, TRUE, 'cam_03', 75, NOW() - INTERVAL '2 days 10:30:00')
    RETURNING id INTO r_11;

    -- Day 2: Unknown person in corridor
    INSERT INTO recognition_logs
        (id, person_id, recognition_type, face_confidence, gait_confidence, fusion_confidence,
         is_identified, camera_id, processing_time_ms, timestamp)
    VALUES (uuid_generate_v4(), NULL, 'face', 0.44, NULL, NULL, FALSE, 'cam_02', 67, NOW() - INTERVAL '2 days 16:20:00')
    RETURNING id INTO r_12;

    -- Day 1: Alice
    INSERT INTO recognition_logs
        (id, person_id, recognition_type, face_confidence, gait_confidence, fusion_confidence,
         is_identified, camera_id, processing_time_ms, timestamp)
    VALUES (uuid_generate_v4(), v_alice, 'fusion', 0.975, 0.888, 0.951, TRUE, 'cam_01', 84, NOW() - INTERVAL '1 day 08:10:00')
    RETURNING id INTO r_13;

    -- Day 1: Parking unknown
    INSERT INTO recognition_logs
        (id, person_id, recognition_type, face_confidence, gait_confidence, fusion_confidence,
         is_identified, camera_id, processing_time_ms, timestamp)
    VALUES (uuid_generate_v4(), NULL, 'gait', NULL, 0.48, NULL, FALSE, 'cam_04', 110, NOW() - INTERVAL '1 day 21:05:00')
    RETURNING id INTO r_14;

    -- Today: Bob morning
    INSERT INTO recognition_logs
        (id, person_id, recognition_type, face_confidence, gait_confidence, fusion_confidence,
         is_identified, camera_id, processing_time_ms, timestamp)
    VALUES (uuid_generate_v4(), v_bob, 'fusion', 0.962, 0.878, 0.935, TRUE, 'cam_01', 89, NOW() - INTERVAL '3 hours')
    RETURNING id INTO r_15;

    -- Today: Carol
    INSERT INTO recognition_logs
        (id, person_id, recognition_type, face_confidence, gait_confidence, fusion_confidence,
         is_identified, camera_id, processing_time_ms, timestamp)
    VALUES (uuid_generate_v4(), v_carol, 'face', 0.958, NULL, NULL, TRUE, 'cam_02', 62, NOW() - INTERVAL '1 hour')
    RETURNING id INTO r_16;

    -- Today: Alice latest
    INSERT INTO recognition_logs
        (id, person_id, recognition_type, face_confidence, gait_confidence, fusion_confidence,
         is_identified, camera_id, processing_time_ms, timestamp)
    VALUES (uuid_generate_v4(), v_alice, 'fusion', 0.981, 0.913, 0.963, TRUE, 'cam_01', 81, NOW() - INTERVAL '30 minutes')
    RETURNING id INTO r_17;

    -- Today: unknown person -> will get alert
    INSERT INTO recognition_logs
        (id, person_id, recognition_type, face_confidence, gait_confidence, fusion_confidence,
         is_identified, camera_id, processing_time_ms, timestamp)
    VALUES (uuid_generate_v4(), NULL, 'fusion', 0.35, 0.31, 0.33, FALSE, 'cam_03', 102, NOW() - INTERVAL '10 minutes')
    RETURNING id INTO r_18;

    -- ---------------------------------------------------------------------------
    -- ALERTS  (linked to some of the recognition events above)
    -- ---------------------------------------------------------------------------
    INSERT INTO alerts (alert_type, severity, description, recognition_log_id, camera_id, is_resolved, resolved_by, resolved_at, resolution_notes)
    VALUES
        -- r_03: unknown person at entrance (resolved)
        ('unknown_person', 'high',
         'Unidentified individual detected at main entrance. Confidence 39% — below 70% threshold.',
         r_03, 'cam_01', TRUE,
         'a1b2c3d4-0002-0002-0002-000000000002',
         NOW() - INTERVAL '6 days 15:00:00',
         'Reviewed CCTV footage. Confirmed vendor delivery personnel. Added to whitelist.'),

        -- r_06: low confidence gait (resolved)
        ('low_confidence', 'medium',
         'Gait recognition confidence 52% in parking lot. Person not identified.',
         r_06, 'cam_04', TRUE,
         'a1b2c3d4-0002-0002-0002-000000000002',
         NOW() - INTERVAL '5 days 08:00:00',
         'Poor lighting conditions; no threat identified.'),

        -- r_08: suspected intrusion in server room at 2am (NOT resolved -> critical)
        ('intrusion', 'critical',
         'Unknown person detected in server room at 02:17. Access is restricted after hours.',
         r_08, 'cam_03', FALSE, NULL, NULL, NULL),

        -- r_12: unknown in corridor (medium)
        ('unknown_person', 'medium',
         'Unidentified individual in corridor. Face confidence 44%.',
         r_12, 'cam_02', TRUE,
         'a1b2c3d4-0001-0001-0001-000000000001',
         NOW() - INTERVAL '2 days 17:00:00',
         'Turned out to be a contractor with visitor badge. System updated.'),

        -- r_14: repeat unknown in parking (low)
        ('unknown_person', 'low',
         'Unknown person detected in parking lot after 21:00.',
         r_14, 'cam_04', FALSE, NULL, NULL, NULL),

        -- r_18: today unknown in server room (critical, unresolved)
        ('intrusion', 'critical',
         'Unauthorized access attempt detected at server room camera. Confidence 33%.',
         r_18, 'cam_03', FALSE, NULL, NULL, NULL),

        -- Standalone system_error alert
        ('system_error', 'high',
         'GPU inference queue backed up: processing latency exceeded 500ms for 30 consecutive frames.',
         NULL, 'cam_01', TRUE,
         'a1b2c3d4-0001-0001-0001-000000000001',
         NOW() - INTERVAL '3 days 12:00:00',
         'Increased GPU batch size from 4 to 8. Latency normalized.'),

        -- Camera offline alert
        ('camera_offline', 'medium',
         'cam_05 (Lab Entrance) went offline and has not reconnected.',
         NULL, 'cam_05', FALSE, NULL, NULL, NULL);

END $$;

-- ---------------------------------------------------------------------------
-- SYSTEM METRICS  (representative performance data over 24 hours)
-- ---------------------------------------------------------------------------
INSERT INTO system_metrics (metric_name, metric_value, unit, camera_id, timestamp)
SELECT
    metric_name,
    metric_value,
    unit,
    camera_id,
    ts
FROM (
    VALUES
        -- Face recognition accuracy
        ('face_recognition_accuracy', 0.9721, 'ratio', 'cam_01', NOW() - INTERVAL '24 hours'),
        ('face_recognition_accuracy', 0.9745, 'ratio', 'cam_01', NOW() - INTERVAL '20 hours'),
        ('face_recognition_accuracy', 0.9699, 'ratio', 'cam_01', NOW() - INTERVAL '16 hours'),
        ('face_recognition_accuracy', 0.9731, 'ratio', 'cam_01', NOW() - INTERVAL '12 hours'),
        ('face_recognition_accuracy', 0.9758, 'ratio', 'cam_01', NOW() - INTERVAL '8 hours'),
        ('face_recognition_accuracy', 0.9742, 'ratio', 'cam_01', NOW() - INTERVAL '4 hours'),
        ('face_recognition_accuracy', 0.9766, 'ratio', 'cam_01', NOW() - INTERVAL '1 hour'),

        -- Gait recognition accuracy
        ('gait_recognition_accuracy', 0.8843, 'ratio', 'cam_01', NOW() - INTERVAL '24 hours'),
        ('gait_recognition_accuracy', 0.8861, 'ratio', 'cam_01', NOW() - INTERVAL '12 hours'),
        ('gait_recognition_accuracy', 0.8899, 'ratio', 'cam_01', NOW() - INTERVAL '4 hours'),
        ('gait_recognition_accuracy', 0.8912, 'ratio', 'cam_01', NOW() - INTERVAL '1 hour'),

        -- Fusion accuracy
        ('fusion_accuracy', 0.9634, 'ratio', 'cam_01', NOW() - INTERVAL '24 hours'),
        ('fusion_accuracy', 0.9651, 'ratio', 'cam_01', NOW() - INTERVAL '12 hours'),
        ('fusion_accuracy', 0.9672, 'ratio', 'cam_01', NOW() - INTERVAL '4 hours'),
        ('fusion_accuracy', 0.9688, 'ratio', 'cam_01', NOW() - INTERVAL '1 hour'),

        -- Inference latency (ms)
        ('inference_latency_ms', 87.4,  'ms', 'cam_01', NOW() - INTERVAL '24 hours'),
        ('inference_latency_ms', 91.2,  'ms', 'cam_01', NOW() - INTERVAL '20 hours'),
        ('inference_latency_ms', 543.0, 'ms', 'cam_01', NOW() - INTERVAL '16 hours'),  -- spike event
        ('inference_latency_ms', 88.7,  'ms', 'cam_01', NOW() - INTERVAL '12 hours'),
        ('inference_latency_ms', 85.1,  'ms', 'cam_01', NOW() - INTERVAL '8 hours'),
        ('inference_latency_ms', 83.6,  'ms', 'cam_01', NOW() - INTERVAL '4 hours'),
        ('inference_latency_ms', 81.9,  'ms', 'cam_01', NOW() - INTERVAL '1 hour'),

        -- Frames per second
        ('fps', 28.4, 'fps', 'cam_01', NOW() - INTERVAL '24 hours'),
        ('fps', 29.1, 'fps', 'cam_01', NOW() - INTERVAL '12 hours'),
        ('fps', 29.7, 'fps', 'cam_01', NOW() - INTERVAL '4 hours'),
        ('fps', 30.0, 'fps', 'cam_01', NOW() - INTERVAL '1 hour'),

        -- GPU utilization
        ('gpu_utilization', 0.62, 'ratio', NULL, NOW() - INTERVAL '24 hours'),
        ('gpu_utilization', 0.71, 'ratio', NULL, NOW() - INTERVAL '12 hours'),
        ('gpu_utilization', 0.68, 'ratio', NULL, NOW() - INTERVAL '4 hours'),
        ('gpu_utilization', 0.65, 'ratio', NULL, NOW() - INTERVAL '1 hour'),

        -- CPU utilization
        ('cpu_utilization', 0.38, 'ratio', NULL, NOW() - INTERVAL '24 hours'),
        ('cpu_utilization', 0.42, 'ratio', NULL, NOW() - INTERVAL '12 hours'),
        ('cpu_utilization', 0.41, 'ratio', NULL, NOW() - INTERVAL '4 hours'),
        ('cpu_utilization', 0.39, 'ratio', NULL, NOW() - INTERVAL '1 hour'),

        -- Memory usage (GB)
        ('memory_usage_gb', 6.2, 'GB', NULL, NOW() - INTERVAL '24 hours'),
        ('memory_usage_gb', 6.7, 'GB', NULL, NOW() - INTERVAL '12 hours'),
        ('memory_usage_gb', 6.5, 'GB', NULL, NOW() - INTERVAL '4 hours'),
        ('memory_usage_gb', 6.4, 'GB', NULL, NOW() - INTERVAL '1 hour'),

        -- FAR / FRR
        ('false_acceptance_rate', 0.0032, 'ratio', NULL, NOW() - INTERVAL '24 hours'),
        ('false_acceptance_rate', 0.0029, 'ratio', NULL, NOW() - INTERVAL '1 hour'),
        ('false_rejection_rate',  0.0141, 'ratio', NULL, NOW() - INTERVAL '24 hours'),
        ('false_rejection_rate',  0.0138, 'ratio', NULL, NOW() - INTERVAL '1 hour')
) AS t(metric_name, metric_value, unit, camera_id, ts);

-- ---------------------------------------------------------------------------
-- TRAINING JOBS
-- ---------------------------------------------------------------------------
INSERT INTO training_jobs (
    job_name, job_type, status, started_by, dataset_path, model_output_path,
    config, metrics, epochs_completed, total_epochs, started_at, completed_at, created_at
)
VALUES
    (
        'FaceNet Baseline Training',
        'face',
        'completed',
        'a1b2c3d4-0001-0001-0001-000000000001',
        'datasets/lfw/processed',
        'models/face/facenet_v1.pt',
        '{"learning_rate": 0.001, "batch_size": 64, "optimizer": "adam",
          "epochs": 50, "embedding_dim": 512, "loss": "triplet",
          "margin": 0.2, "augmentation": true}',
        '{"final_accuracy": 0.9721, "val_accuracy": 0.9645, "far": 0.0032,
          "frr": 0.0141, "eer": 0.0086, "training_loss": 0.0423}',
        50, 50,
        NOW() - INTERVAL '30 days',
        NOW() - INTERVAL '29 days 14 hours',
        NOW() - INTERVAL '30 days'
    ),
    (
        'GaitSet Baseline Training',
        'gait',
        'completed',
        'a1b2c3d4-0001-0001-0001-000000000001',
        'datasets/casia-b/processed',
        'models/gait/gaitset_v1.pt',
        '{"learning_rate": 0.0001, "batch_size": 32, "optimizer": "adam",
          "epochs": 80, "embedding_dim": 256, "sequence_length": 30,
          "hidden_dim": 512, "num_layers": 2}',
        '{"final_accuracy": 0.8843, "val_accuracy": 0.8712, "rank1": 0.9134,
          "rank5": 0.9821, "training_loss": 0.1247}',
        80, 80,
        NOW() - INTERVAL '25 days',
        NOW() - INTERVAL '23 days 8 hours',
        NOW() - INTERVAL '25 days'
    ),
    (
        'Fusion Model Training',
        'fusion',
        'completed',
        'a1b2c3d4-0001-0001-0001-000000000001',
        'datasets/combined/processed',
        'models/fusion/fusion_v1.pt',
        '{"face_weight": 0.65, "gait_weight": 0.35, "fusion_method": "weighted_sum",
          "threshold": 0.70, "calibration": "platt_scaling"}',
        '{"final_accuracy": 0.9634, "far": 0.0021, "frr": 0.0109, "eer": 0.0065}',
        10, 10,
        NOW() - INTERVAL '20 days',
        NOW() - INTERVAL '19 days 22 hours',
        NOW() - INTERVAL '20 days'
    ),
    (
        'FaceNet Fine-Tune v2',
        'face',
        'running',
        'a1b2c3d4-0002-0002-0002-000000000002',
        'datasets/custom/processed',
        'models/face/facenet_v2.pt',
        '{"learning_rate": 0.0001, "batch_size": 32, "optimizer": "adam",
          "epochs": 30, "embedding_dim": 512, "loss": "arcface",
          "scale": 64, "margin": 0.5}',
        NULL,
        18, 30,
        NOW() - INTERVAL '2 hours',
        NULL,
        NOW() - INTERVAL '2 hours 10 minutes'
    ),
    (
        'GaitSet Fine-Tune v2',
        'gait',
        'pending',
        'a1b2c3d4-0001-0001-0001-000000000001',
        'datasets/custom/gait',
        'models/gait/gaitset_v2.pt',
        '{"learning_rate": 0.00005, "batch_size": 16, "epochs": 40}',
        NULL,
        0, 40,
        NULL,
        NULL,
        NOW() - INTERVAL '30 minutes'
    );

-- ---------------------------------------------------------------------------
-- AUDIT LOG entries
-- ---------------------------------------------------------------------------
INSERT INTO audit_log (user_id, action, resource_type, resource_id, new_values, ip_address, timestamp)
VALUES
    ('a1b2c3d4-0001-0001-0001-000000000001', 'LOGIN',  'users',   'a1b2c3d4-0001-0001-0001-000000000001',
        '{"method": "password"}', '192.168.1.10', NOW() - INTERVAL '8 hours'),
    ('a1b2c3d4-0001-0001-0001-000000000001', 'CREATE', 'persons', 'b1c2d3e4-0005-0005-0005-100000000005',
        '{"name": "Eva Chen", "employee_id": "EMP-005"}', '192.168.1.10', NOW() - INTERVAL '20 days'),
    ('a1b2c3d4-0002-0002-0002-000000000002', 'LOGIN',  'users',   'a1b2c3d4-0002-0002-0002-000000000002',
        '{"method": "password"}', '192.168.1.22', NOW() - INTERVAL '3 hours'),
    ('a1b2c3d4-0002-0002-0002-000000000002', 'UPDATE', 'persons', 'b1c2d3e4-0004-0004-0004-100000000004',
        '{"status": "inactive"}', '192.168.1.22', NOW() - INTERVAL '60 days'),
    ('a1b2c3d4-0001-0001-0001-000000000001', 'CREATE', 'training_jobs', NULL,
        '{"job_type": "face", "job_name": "FaceNet Baseline Training"}', '192.168.1.10', NOW() - INTERVAL '30 days');

-- ---------------------------------------------------------------------------
-- Summary
-- ---------------------------------------------------------------------------
DO $$
BEGIN
    RAISE NOTICE '========================================================';
    RAISE NOTICE 'Seed data inserted successfully:';
    RAISE NOTICE '  cameras:           %', (SELECT COUNT(*) FROM cameras);
    RAISE NOTICE '  users:             %', (SELECT COUNT(*) FROM users);
    RAISE NOTICE '  persons:           %', (SELECT COUNT(*) FROM persons);
    RAISE NOTICE '  face_embeddings:   %', (SELECT COUNT(*) FROM face_embeddings);
    RAISE NOTICE '  gait_embeddings:   %', (SELECT COUNT(*) FROM gait_embeddings);
    RAISE NOTICE '  recognition_logs:  %', (SELECT COUNT(*) FROM recognition_logs);
    RAISE NOTICE '  alerts:            %', (SELECT COUNT(*) FROM alerts);
    RAISE NOTICE '  system_metrics:    %', (SELECT COUNT(*) FROM system_metrics);
    RAISE NOTICE '  training_jobs:     %', (SELECT COUNT(*) FROM training_jobs);
    RAISE NOTICE '  audit_log:         %', (SELECT COUNT(*) FROM audit_log);
    RAISE NOTICE '========================================================';
END $$;
