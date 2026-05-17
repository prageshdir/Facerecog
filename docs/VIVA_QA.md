# Viva Questions & Answers
## Deep Learning Approach for Face and Gait Recognition
*MCA Major Project*

---

## Section 1: Project Overview

**Q1. What is the main objective of your project?**

A1. The project builds a real-time AI surveillance system that identifies individuals using two biometric modalities: facial features and walking patterns (gait). Unlike single-modal systems, it fuses face and gait recognition scores using a weighted fusion strategy, enabling accurate identification even when a face is occluded (e.g., masked), poorly lit, or too far from the camera. The system provides a web-based dashboard for live monitoring, alerts management, and analytics.

---

**Q2. Why did you choose multi-modal biometric recognition over single-modal?**

A2. Single-modal systems have inherent limitations — face recognition fails under occlusion, low light, or pose variation, while gait recognition alone is affected by clothing changes and surface conditions. Multi-modal fusion exploits the complementary strengths of both modalities: when face confidence is low (e.g., masked person), the system increases reliance on gait, and vice versa. Research shows multi-modal systems improve accuracy by 5–15% and significantly reduce both FAR and FRR compared to single-modal approaches.

---

**Q3. What are FAR, FRR, and EER? How do they relate to your project?**

A3. FAR (False Acceptance Rate) is the percentage of unauthorized persons incorrectly accepted as known individuals. FRR (False Rejection Rate) is the percentage of authorized persons incorrectly rejected. EER (Equal Error Rate) is the threshold point where FAR equals FRR — lower EER indicates better system performance. Our system targets FAR < 5%, FRR < 7%, and EER < 6% through threshold tuning and multi-modal fusion, which inherently reduces both error types by combining complementary evidence.

---

**Q4. How does your system handle masked faces?**

A4. When MTCNN detects a face but the ArcFace/FaceNet embedding yields a low confidence score (below the configured threshold), the system's adaptive fusion module automatically shifts weight toward the gait modality. We also apply CLAHE (Contrast Limited Adaptive Histogram Equalization) preprocessing for low-light robustness. The YOLOv8 person detector remains effective regardless of face occlusion since it detects the full body silhouette.

---

**Q5. What datasets does your system use for training?**

A5. We use three datasets: (1) **LFW (Labeled Faces in the Wild)** — 13,000+ face images of 5,749 individuals for face recognition training; (2) **CASIA-B** — a gait dataset with 124 subjects captured at 11 camera angles under 3 walking conditions (normal, with bag, with coat) for gait model training; and (3) a **custom webcam dataset** collected at multiple angles for fine-tuning. Data augmentation (random flips, rotations, color jitter, brightness changes) is applied to expand training variety.

---

**Q6. What is the system architecture?**

A6. The system follows a three-tier architecture: (1) **Frontend** — React.js + Tailwind CSS dashboard providing live video monitoring, recognition history, alerts, and analytics; (2) **Backend** — FastAPI REST API server handling authentication, business logic, WebSocket streaming, and AI inference coordination; (3) **Data Layer** — PostgreSQL database storing person profiles, embeddings, recognition logs, and alerts, with Redis for session management and Celery task queue for background model training. The AI pipeline (OpenCV → YOLO → FaceNet/GaitSet → Fusion) runs as a service within the backend.

---

**Q7. How does real-time processing work?**

A7. The frontend captures webcam frames using `react-webcam` at configurable FPS (15–30) and sends them as base64-encoded images over a WebSocket connection. The backend decodes each frame, runs it through the AI pipeline (person detection → face/gait extraction → matching → fusion), and broadcasts the recognition results back via WebSocket within 33–66ms per frame. A connection manager handles multiple concurrent camera streams, and frame buffering accumulates the 30-frame sequences required for gait analysis.

---

**Q8. What database design did you use and why?**

A8. We use PostgreSQL with 8 normalized tables: `users`, `persons`, `face_embeddings`, `gait_embeddings`, `recognition_logs`, `alerts`, `cameras`, and `training_jobs`. Face and gait embeddings are stored as float arrays, enabling retrieval and cosine similarity computation at the application layer. Indexes are placed on `recognition_logs.timestamp`, `recognition_logs.person_id`, `alerts.is_resolved`, and `alerts.severity` for query performance. UUID primary keys prevent enumeration attacks, and foreign key constraints maintain referential integrity.

---

**Q9. How do you secure the system?**

A9. Security is implemented at multiple layers: (1) **Authentication** — JWT (JSON Web Tokens) with 30-minute expiry using HS256 signing; (2) **Password storage** — bcrypt hashing with salt (never plain text); (3) **Authorization** — role-based access control with three roles (admin, operator, viewer); (4) **API security** — all endpoints require valid JWT except `/auth/login`; (5) **Input validation** — Pydantic schemas validate all API inputs; (6) **File uploads** — magic byte validation to prevent malicious file uploads disguised as images; (7) **SQL safety** — SQLAlchemy ORM prevents SQL injection by using parameterized queries.

---

**Q10. What are the performance targets and how do you achieve them?**

A10. Targets: 15–30 FPS processing, >90% face recognition accuracy, >85% gait accuracy, FAR <5%, FRR <7%. Achievement strategies: OpenCV's CLAHE preprocessing improves image quality; MTCNN face detection is optimized with batched processing; YOLOv8 nano model balances speed vs. accuracy; GPU acceleration via CUDA where available; frame skipping for gait (analyze every 2nd frame); connection pooling for database queries; and Redis caching for frequently accessed person embeddings.

---

## Section 2: Deep Learning Theory

**Q11. What is a Convolutional Neural Network (CNN) and why is it used for face recognition?**

A11. A CNN is a deep learning architecture designed to process grid-structured data (like images) through learnable convolutional filters that detect hierarchical features — edges → textures → parts → objects. For face recognition, early layers detect edges and gradient patterns, middle layers detect facial components (eyes, nose, mouth), and deeper layers capture identity-discriminative features. CNNs achieve translation invariance through pooling layers and share weights across spatial positions, making them parameter-efficient compared to fully connected networks for image inputs.

---

**Q12. What is the role of Batch Normalization in your models?**

A12. Batch Normalization (BN) normalizes each layer's activations to have zero mean and unit variance across the training batch, then applies learnable scale (γ) and shift (β) parameters. In our face and gait models, BN serves three purposes: (1) accelerates training by reducing internal covariate shift; (2) acts as a regularizer, reducing the need for dropout in some layers; and (3) makes training less sensitive to the initial learning rate. BN is placed after convolutional layers and before the activation function in our CNN blocks.

---

**Q13. Explain dropout and how it prevents overfitting.**

A13. Dropout randomly deactivates a fraction (e.g., 30%) of neurons during each training forward pass, forcing the network to learn redundant representations and preventing co-adaptation of neurons. At inference time, all neurons are active but their outputs are scaled by the keep probability. In our FaceNetEmbedding model, a Dropout(0.3) layer between the two fully connected layers in the embedding head prevents overfitting when training on smaller datasets. We remove dropout during evaluation by calling `model.eval()`.

---

**Q14. What is transfer learning and how is it used in your project?**

A14. Transfer learning reuses knowledge (weights) from a model pre-trained on a large dataset for a different but related task, avoiding training from scratch. In our face recognition module, we initialize with ResNet50 weights pre-trained on ImageNet (1.2M images, 1000 classes). The early convolutional layers detect generic visual features (edges, textures) applicable to face images. We then replace the final classification head with our custom embedding head (2048→512 dimensions) and fine-tune all layers on the face dataset, achieving faster convergence and better accuracy than random initialization.

---

**Q15. What is the vanishing gradient problem and how does ResNet solve it?**

A15. In deep networks, gradients diminish exponentially as they propagate backward through many layers, making early layers train very slowly. ResNet solves this with **skip connections** (residual connections) that add the input directly to the output: `output = F(x) + x`. This creates gradient highways that bypass deep layer stacks, ensuring gradients flow directly to early layers without vanishing. ResNet50 uses bottleneck blocks with 1×1, 3×3, 1×1 convolutions and residual connections, enabling training of networks with 50+ layers that consistently outperform shallower networks.

---

**Q16. What activation function do you use and why?**

A16. We use ReLU (Rectified Linear Unit) f(x) = max(0, x) as the primary activation. ReLU advantages: (1) computationally cheap (simple threshold); (2) non-saturating for positive inputs, preventing vanishing gradients; (3) promotes sparse activations (neurons output exactly 0), improving model interpretability. For the embedding output we use L2 normalization (not an activation), ensuring all embeddings lie on a unit hypersphere, which is required for meaningful cosine similarity comparison. We avoid sigmoid in deep layers due to gradient saturation.

---

**Q17. What is L2 normalization in the context of embeddings?**

A17. L2 normalization divides each embedding vector by its L2 norm (Euclidean length), ensuring the result has unit length: `e_norm = e / ||e||₂`. When embeddings are L2-normalized, the dot product between two embeddings equals their cosine similarity (cos θ = a·b when ||a||=||b||=1). This is critical for face/gait matching: cosine similarity is invariant to the scale of feature vectors, making threshold selection consistent across different inputs. Both FaceNetEmbedding and GaitRecognitionModel output L2-normalized embeddings using `F.normalize(x, p=2, dim=1)`.

---

**Q18. Explain pooling layers and their purpose.**

A18. Pooling layers reduce spatial dimensions while retaining important features, serving two purposes: (1) **Translation invariance** — MaxPool takes the maximum value in each region, making the network robust to small spatial shifts in the input; (2) **Dimensionality reduction** — reduces computation and parameter count in subsequent layers. Our CNN uses MaxPool2d(2) to halve spatial dimensions at each stage (128→64→32→16) and AdaptiveAvgPool2d(4,4) at the end to produce a fixed-size feature map regardless of input resolution, enabling variable-size input processing.

---

**Q19. What is an epoch, batch size, and learning rate in the context of your training?**

A19. An **epoch** is one complete pass through the entire training dataset. We train for up to 50 epochs with early stopping if validation loss doesn't improve for 10 epochs. **Batch size** is the number of samples processed before each gradient update — we use 32 for face training (balancing gradient noise and memory). **Learning rate** (lr=0.001) controls the step size of gradient descent updates — too high causes divergence, too low causes slow convergence. We use **CosineAnnealingLR** scheduler which gradually reduces lr from 0.001 to 1e-6 over training epochs, improving final accuracy.

---

**Q20. What is the difference between training, validation, and test sets?**

A20. The **training set** (70%) is used to update model weights via gradient descent. The **validation set** (15%) is used during training to tune hyperparameters and detect overfitting — we evaluate FAR/FRR on this set after each epoch. The **test set** (15%) is held out completely until final evaluation, providing an unbiased estimate of real-world performance. The `data_preparation.py` script performs this split while ensuring no person appears in multiple sets (subject-disjoint split), preventing data leakage which would inflate reported accuracy.

---

## Section 3: Face Recognition

**Q21. What is FaceNet and how does it work?**

A21. FaceNet (Schroff et al., 2015) is a face recognition system that maps face images to a compact 128-512 dimensional Euclidean embedding space where distances directly correspond to face similarity. Key contributions: (1) uses a deep CNN (Inception-based) to extract embeddings; (2) optimizes **triplet loss** which ensures anchor-positive distance < anchor-negative distance + margin; (3) learns a direct image-to-embedding mapping without softmax classification, enabling open-set recognition (recognizing people not seen during training). In our implementation, we use a ResNet50 backbone with a custom 512-dim embedding head.

---

**Q22. What is ArcFace (Additive Angular Margin Loss)?**

A22. ArcFace (Deng et al., 2019) is a face recognition loss function that adds an additive angular margin m to the target angle between the embedding and the class weight vector in the cosine space: logit = cos(θ + m). This directly maximizes the geodesic distance margin on a hypersphere, resulting in more discriminative embeddings than softmax or triplet loss. Parameters: scale s=64 (controls decision boundary sharpness) and margin m=0.5 (angular margin ≈ 29°). ArcFace achieves state-of-the-art on LFW, achieving 99.83% accuracy, making it superior to standard cross-entropy for face recognition.

---

**Q23. Explain triplet loss and how triplets are selected.**

A23. Triplet loss optimizes embeddings so that the distance from an anchor (A) to a positive sample (P, same person) is smaller than the distance to a negative (N, different person) by at least margin m: L = max(0, d(A,P) - d(A,N) + m). Random triplet selection is inefficient as most triplets are trivially satisfied. We use **semi-hard negative mining**: for each anchor-positive pair, we select negatives where d(A,N) > d(A,P) but d(A,N) < d(A,P) + margin. These "semi-hard" negatives provide meaningful gradients without collapsing to degenerate solutions, significantly improving convergence speed and final embedding quality.

---

**Q24. What is MTCNN and why is it used for face detection?**

A24. MTCNN (Multi-task Cascaded Convolutional Networks, Zhang et al., 2016) is a three-stage face detection pipeline: (1) **P-Net** (Proposal Network) — shallow CNN that generates candidate face bounding boxes; (2) **R-Net** (Refinement Network) — filters candidates from P-Net; (3) **O-Net** (Output Network) — final refinement with facial landmark detection (5 points). MTCNN simultaneously handles face detection, bounding box regression, and landmark localization in a single forward pass, achieving high accuracy at multiple scales. We use `facenet-pytorch` which provides a GPU-accelerated MTCNN implementation.

---

**Q25. How does cosine similarity work for face matching?**

A25. Cosine similarity measures the angle between two embedding vectors: cos(θ) = (a · b) / (||a|| × ||b||). For L2-normalized embeddings, this simplifies to the dot product: cos(θ) = a · b. Values range from -1 (opposite) to +1 (identical), with higher values indicating more similar faces. We use a threshold of 0.6 — pairs with cosine similarity > 0.6 are considered the same person. During recognition, we compare the query embedding against all stored embeddings and return the person with the highest similarity above the threshold. The `find_match` function implements this linear search (or FAISS for large databases).

---

**Q26. What is face alignment and why is it important?**

A26. Face alignment normalizes the position, scale, and orientation of a detected face before passing it to the recognition model. MTCNN detects 5 facial landmarks (left eye, right eye, nose, left mouth corner, right mouth corner) and uses affine transformation to align the face to a canonical template (eyes at fixed positions). This is critical because: (1) eliminates in-plane rotation variation; (2) standardizes face scale and position; (3) significantly improves recognition accuracy — aligned faces achieve 2–5% higher accuracy on LFW. We crop and resize aligned faces to 160×160 pixels before embedding extraction.

---

**Q27. How do you handle the "one-shot learning" scenario for new persons?**

A27. Our system supports enrollment with a single face image per person, which is the practical reality for new registrations. The FaceNet embedding model maps each face to a 512-dimensional vector, so recognizing a new person only requires storing one embedding without retraining. When multiple face samples are available, we store multiple embeddings per person and use the highest similarity score during matching. For the gait model, we aggregate multiple sequence embeddings by mean pooling. This enables immediate deployment of new persons without expensive model retraining.

---

**Q28. What preprocessing steps does your system apply to face images?**

A28. Our preprocessing pipeline (`preprocessing.py`) applies: (1) **CLAHE** — adaptive histogram equalization to improve contrast in low-light conditions; (2) **Resizing** — scale face crop to 160×160 pixels (FaceNet standard); (3) **Normalization** — subtract ImageNet mean [0.485, 0.456, 0.406] and divide by std [0.229, 0.224, 0.225] to match pre-training distribution; (4) **Quality validation** — compute blur score (Laplacian variance), brightness, and contrast metrics to reject poor-quality frames before embedding extraction; (5) **Base64 decoding** — decode WebSocket-transmitted frames efficiently.

---

**Q29. What is the difference between open-set and closed-set recognition?**

A29. **Closed-set recognition** assumes the query always belongs to one of N known identities — the model simply classifies into N classes. **Open-set recognition** handles queries from unknown identities not in the database — the model must both identify known persons and reject unknowns. Our system implements open-set recognition: embeddings are compared against the database using cosine similarity, and if the maximum similarity is below the threshold (0.6 for face), the person is classified as "Unknown" and an alert is generated. This is more realistic for surveillance where unknown persons regularly appear.

---

**Q30. How does your system handle multiple faces in a single frame?**

A30. The `detect_faces` function in `face_recognition_service.py` uses MTCNN to detect all faces in a frame simultaneously, returning a list of bounding boxes sorted by confidence. For each detected face, we extract an independent embedding and perform matching against the person database. All recognition results (potentially multiple persons) are returned and displayed with individual bounding boxes and name labels on the frontend's canvas overlay. We apply Non-Maximum Suppression (NMS) to remove overlapping detections, keeping only the highest-confidence bounding box for each face region.

---

## Section 4: Gait Recognition

**Q31. What is gait recognition and why is it useful?**

A31. Gait recognition is a biometric identification method based on a person's unique walking pattern — the way they move their limbs, torso posture, stride length, and cadence. Unlike face recognition, gait is a **remote biometric** observable from 10–50 meters away without subject cooperation, making it ideal for surveillance scenarios. It is also more resistant to disguise attempts (difficult to consistently alter one's walking pattern). The CASIA-B dataset demonstrates that gait recognition achieves >85% accuracy across different viewing angles and clothing conditions when combined with CNN+LSTM architectures.

---

**Q32. What is a silhouette and why is it used for gait recognition?**

A32. A silhouette is a binary mask (0/1) representing the foreground person's shape against the background. Silhouettes are used because they: (1) capture body shape and movement without appearance details (clothing color, texture) that vary across sessions; (2) are compact (single-channel binary image vs. RGB frame); (3) privacy-preserving (no facial features visible); (4) invariant to illumination changes. We extract silhouettes using Gaussian Mixture Model background subtraction (MOG2), followed by morphological operations (opening, closing, dilation) to clean noise and fill gaps in the foreground mask.

---

**Q33. Explain MOG2 background subtraction.**

A33. MOG2 (Mixture of Gaussians v2, Zivkovic 2004) models each pixel's temporal intensity distribution as a mixture of K Gaussian distributions (K=5 by default). During processing: (1) each incoming pixel is compared against the stored Gaussians; (2) if it matches a background Gaussian, it's classified as background; (3) if not, it's classified as foreground (the person); (4) the model continuously updates Gaussian parameters, adapting to slow background changes (lighting shifts, waving trees). We set `varThreshold=40` for sensitivity and `learningRate=0.01` for adaptation speed. Shadow detection is enabled to distinguish person shadows from the person itself.

---

**Q34. What is GEI (Gait Energy Image) and how does it differ from your approach?**

A34. GEI averages all silhouette frames in a gait cycle into a single grayscale image where each pixel represents temporal motion energy. GEI is simple and compact but loses temporal ordering information — two persons with identical average shapes but different temporal patterns would have similar GEIs. Our CNN+LSTM approach instead: (1) extracts per-frame features using the SilhouetteCNN; (2) feeds the feature sequence into a bidirectional LSTM that models temporal dependencies and orderings. This captures dynamic gait patterns (step frequency, limb acceleration phases) that GEI loses, achieving higher accuracy especially for similar-build individuals.

---

**Q35. How does the LSTM process gait sequences?**

A35. Our GaitLSTM receives a sequence of CNN features `(batch, seq_len=30, feature_dim=256)`. At each time step t, the LSTM cell updates its hidden state `h_t` and cell state `c_t` using the input and previous states via forget gate, input gate, and output gate. We use a **bidirectional LSTM** (2 layers, hidden_dim=256) that processes the sequence forward and backward, capturing both past and future context at each step. The final embedding is obtained by **mean pooling** over all time steps (rather than using only the final hidden state), which is more robust to varying gait cycle lengths and captures the entire sequence's characteristics.

---

**Q36. Why use 30 frames for gait sequence analysis?**

A36. Approximately 30 frames at 30 FPS captures 1 full second of walking, which typically contains 1–2 complete gait cycles (a full cycle = two steps = ~0.5–1.0s). Research shows that 1–2 cycles are sufficient for reliable gait embedding extraction — too few frames miss the full pattern, too many add noise from multiple cycles. Our `VideoBuffer` maintains a sliding window of 30 consecutive frames, updated with each new frame. This allows continuous gait embedding computation as the person walks through the camera's field of view, rather than requiring a full stop-and-walk sequence.

---

**Q37. How do you handle different camera angles for gait recognition?**

A37. Camera angle is a major challenge for gait recognition — the same person walking at 0° (toward camera) vs. 90° (side view) produces very different silhouettes. Our approach: (1) **Training diversity** — CASIA-B provides silhouettes at 11 angles (0°, 18°, 36°, ..., 180°), and we train on all angles; (2) **Cross-view invariant features** — the LSTM learns to extract angle-invariant temporal patterns; (3) **Camera metadata** — each recognition log records the camera ID, and we can use camera-specific model weights if available; (4) **Adaptive fusion** — if gait confidence is low due to unfavorable angle, the fusion system increases reliance on face recognition.

---

**Q38. What is YOLOv8 and why did you use it for person detection?**

A38. YOLOv8 (You Only Look Once v8, Ultralytics 2023) is a state-of-the-art real-time object detection model that predicts bounding boxes and class probabilities in a single neural network forward pass. We use it for **person detection** (class 0 in COCO) to locate each person in the frame before gait silhouette extraction. YOLOv8 advantages: (1) real-time performance (YOLOv8n runs at 80+ FPS on GPU); (2) high mAP on person detection; (3) handles multiple persons simultaneously; (4) `ultralytics` library provides easy Python integration; (5) robust to occlusion and scale variation. We run YOLOv8n (nano, fastest) with `conf=0.5` and `classes=[0]`.

---

## Section 5: Fusion & System Design

**Q39. What is decision-level fusion vs. feature-level fusion?**

A39. **Feature-level fusion** concatenates raw embeddings from both modalities (`[face_emb; gait_emb]`) and passes the combined vector to a joint classifier, learning cross-modal correlations but requiring both modalities to extract features simultaneously. **Decision-level fusion** (our primary approach) makes independent decisions per modality (face score, gait score) and combines the final confidence scores: `fused = w_face × face_score + w_gait × gait_score`. Decision-level fusion is more flexible — it handles modality absence gracefully (if no face detected, use gait only), is easier to interpret, and allows per-camera threshold tuning. Our `AdaptiveFusionModule` implements a learned attention mechanism as a middle ground.

---

**Q40. What is adaptive fusion and when does it activate?**

A40. Adaptive fusion adjusts the fusion weights dynamically based on confidence in each modality. When the face recognition model returns a confidence below 0.4 (e.g., masked face, extreme lighting), the system detects "occlusion" and automatically increases the gait weight: `w_gait = min(1.0, base_gait_weight + occlusion_level * 0.4)`. The face weight is reduced correspondingly. This prevents low-quality face estimates from corrupting the fusion result. The `adaptive_fusion` method in `FusionService` implements this: if both modalities are available with reasonable confidence, it uses weighted fusion; if only one is reliable, it falls back to single-modality.

---

**Q41. How do you compute the final fusion confidence score?**

A41. The fusion score is computed as: `fused = (w_face × norm_face) + (w_gait × norm_gait)`, where default weights are `w_face=0.6, w_gait=0.4` (configurable via settings). `norm_face` and `norm_gait` are the cosine similarity scores for the matched person from each modality (range 0–1). If both modalities identify the same person, the fused score is typically 0.7–0.95. If they identify different persons (a "conflict"), we choose the person with higher individual confidence and flag the event for review. The decision threshold is 0.5 — persons with fused score > 0.5 are identified, below are marked as unknown.

---

**Q42. What happens when only one modality is available?**

A42. The `WeightedFusionModule.fuse()` method handles modality absence explicitly: if `face_available=True, gait_available=False` (e.g., person static or gait sequence incomplete), only the face score is used with the decision threshold applied directly. If `gait_available=True, face_available=False` (face fully occluded), only gait is used. If neither is available (detection failure), the person is immediately classified as "Unknown" and an alert is generated. This graceful degradation ensures the system continues operating meaningfully even in challenging conditions rather than crashing or waiting indefinitely.

---

## Section 6: Backend & API Design

**Q43. Why did you choose FastAPI over Flask or Django?**

A43. FastAPI offers several advantages: (1) **Async support** — native `async/await` via ASGI (Uvicorn), enabling high concurrency for WebSocket connections and I/O-bound AI inference without blocking; (2) **Automatic documentation** — generates Swagger UI and ReDoc from Pydantic schemas; (3) **Type safety** — Pydantic validation catches request errors at the boundary; (4) **Performance** — benchmarks show FastAPI is 2–10× faster than Flask for I/O-heavy workloads; (5) **WebSocket support** — built-in WebSocket handling for real-time streaming; (6) **Dependency injection** — clean pattern for database sessions and authentication. Flask lacks async support; Django is over-engineered for a REST API.

---

**Q44. How does JWT authentication work in your system?**

A44. Authentication flow: (1) User sends `POST /auth/login` with credentials; (2) Backend verifies password against bcrypt hash; (3) Creates a JWT containing `{sub: user_id, role: "admin", exp: now+30min}` signed with HS256 and the SECRET_KEY; (4) Returns token to client; (5) All subsequent requests include `Authorization: Bearer <token>` header; (6) Each protected endpoint calls `get_current_user` dependency which decodes the JWT, validates expiry, and fetches the user from the database; (7) The `require_admin` and `require_operator` dependencies chain on top to enforce role-based access.

---

**Q45. What is SQLAlchemy and why use async version?**

A45. SQLAlchemy is a Python ORM (Object-Relational Mapper) that allows database operations using Python objects instead of raw SQL. The **async version** (`sqlalchemy[asyncio]` with `asyncpg` driver) enables non-blocking database queries using Python's async/await syntax. In a real-time surveillance system, the backend handles many concurrent WebSocket connections + API requests simultaneously. Synchronous database queries would block the event loop, degrading WebSocket performance. Async queries allow FastAPI to process other requests while waiting for database I/O, crucial for maintaining low-latency WebSocket streaming at 15–30 FPS.

---

**Q46. How does the WebSocket real-time streaming work?**

A46. The `ConnectionManager` class manages a list of active WebSocket connections grouped by topic (general, recognition, alerts). The recognition router exposes `WS /recognition/live` — on connection, the backend continuously reads incoming frames (base64 JSON), processes them through the AI pipeline, and sends recognition results back on the same WebSocket. Simultaneously, the `broadcast_alert` method pushes alert events to all connected clients subscribed to the alerts topic. The frontend's `useWebSocket` hook maintains the connection with exponential-backoff reconnection (2s, 4s, 8s, 16s) for resilience.

---

## Section 7: Evaluation Metrics

**Q47. How do you plot and interpret the ROC curve?**

A47. The ROC (Receiver Operating Characteristic) curve plots TPR (True Positive Rate = 1 - FRR) on the Y-axis against FPR (False Positive Rate = FAR) on the X-axis across all possible threshold values. A perfect classifier has AUC (Area Under Curve) = 1.0; random guessing has AUC = 0.5. Our `evaluate.py` computes embeddings for the test set, calculates all pairwise cosine similarities, then sweeps thresholds from 0 to 1 to generate the curve. The EER point (where ROC crosses the diagonal of the unit square) provides a single threshold-independent performance metric. We also report ROC-AUC as our primary scalar performance metric.

---

**Q48. What is the CMC curve and how does it differ from ROC?**

A48. The CMC (Cumulative Match Characteristic) curve is specific to **identification** (closed-set 1:N search), plotting rank-k accuracy on Y-axis — the probability that the true identity appears in the top-k matches. Rank-1 accuracy (most important) is the probability of the correct person being the top result. The ROC curve measures verification performance (1:1 comparison), while CMC measures identification performance (1:N search). Our `evaluate.py` generates both: CMC is computed by ranking all gallery embeddings by similarity to each query and checking the position of the true match.

---

**Q49. What is precision, recall, and F1-score in the context of recognition?**

A49. In recognition as a binary classifier (identified vs. unknown): **Precision** = TP/(TP+FP) — of all persons the system said were identified, what fraction were correct (high precision = few false alarms); **Recall** = TP/(TP+FN) = 1-FRR — of all known persons, what fraction did the system correctly identify (high recall = few missed identifications). **F1-score** = 2×(Precision×Recall)/(Precision+Recall) — harmonic mean balancing both. In security surveillance, we prioritize recall (catch all known persons) at the cost of some false positives, but our system allows tuning the fusion threshold to shift the precision-recall tradeoff.

---

**Q50. What future enhancements would you add to this project?**

A50. Key future enhancements: (1) **Re-identification across cameras** — track the same person across multiple non-overlapping camera views using appearance + gait features; (2) **3D gait analysis** — use depth cameras (RGB-D) for pose estimation (OpenPose/MediaPipe) enabling 3D skeletal gait features invariant to viewpoint; (3) **Emotion detection** — integrate facial expression recognition for additional behavioral analysis; (4) **Edge deployment** — optimize models with TensorRT/ONNX for real-time inference on edge devices (NVIDIA Jetson); (5) **Federated learning** — train on distributed cameras without centralizing raw data, addressing privacy concerns; (6) **Continual learning** — online model adaptation as new persons are added without catastrophic forgetting.
