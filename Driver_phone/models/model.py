"""
Multi-modal driver distraction detection model
Combines ConvNeXt-Tiny + MediaPipe + YOLO11n with Bi-LSTM fusion
"""
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ConvNeXt_Tiny_Weights
import mediapipe as mp
import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class ConvNeXtSpatialExtractor(nn.Module):
    """
    Extract spatial features using ConvNeXt-Tiny
    Output: 768-dim feature vector per frame
    """
    def __init__(self, pretrained=True, freeze_backbone=False):
        super().__init__()
        
        # Load pretrained ConvNeXt-Tiny
        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        convnext = models.convnext_tiny(weights=weights)
        
        # Remove classification head, keep feature extractor
        self.features = nn.Sequential(*list(convnext.children())[:-1])  # Remove classifier
        
        # Freeze backbone if specified
        if freeze_backbone:
            for param in self.features.parameters():
                param.requires_grad = False
        
        self.feature_dim = 768
    
    def forward(self, x):
        """
        Args:
            x: (B, T, C, H, W) - batch of sequences
        Returns:
            features: (B, T, 768) - spatial features per frame
        """
        B, T, C, H, W = x.shape
        
        # Reshape to process all frames at once
        x = x.view(B * T, C, H, W)
        
        # Extract features
        features = self.features(x)  # (B*T, 768, 1, 1)
        features = features.squeeze(-1).squeeze(-1)  # (B*T, 768)
        
        # Reshape back to sequence
        features = features.view(B, T, self.feature_dim)
        
        return features


class MediaPipeGeometricExtractor(nn.Module):
    """
    Extract geometric features using MediaPipe Holistic
    Outputs hand landmarks, face orientation, and derived geometric features
    """
    def __init__(self):
        super().__init__()
        
        # MediaPipe holistic model
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Feature dimensions
        self.hand_landmarks = 21  # points per hand
        self.face_landmarks = 468  # face mesh points
        
        # Compression layer to reduce dimensionality
        # Raw: (21*2*3 + 468*3 + derived) = ~1500+ dims → compress to 256
        self.compress = nn.Sequential(
            nn.Linear(1536, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256)
        )
        
        self.feature_dim = 256
    
    def extract_landmarks(self, frame):
        """
        Extract landmarks from single frame
        Args:
            frame: numpy array (H, W, 3) in RGB
        Returns:
            features: 1536-dim feature vector
        """
        # Process frame
        results = self.holistic.process(frame)
        
        # Initialize feature vector
        features = np.zeros(1536)
        
        idx = 0
        
        # Left hand landmarks (21 * 3 = 63)
        if results.left_hand_landmarks:
            for landmark in results.left_hand_landmarks.landmark:
                features[idx:idx+3] = [landmark.x, landmark.y, landmark.z]
                idx += 3
        else:
            idx += 63
        
        # Right hand landmarks (21 * 3 = 63)
        if results.right_hand_landmarks:
            for landmark in results.right_hand_landmarks.landmark:
                features[idx:idx+3] = [landmark.x, landmark.y, landmark.z]
                idx += 3
        else:
            idx += 63
        
        # Face landmarks (sample 200 key points * 3 = 600)
        if results.face_landmarks:
            # Sample key facial points (not all 468)
            key_indices = list(range(0, 468, 2))[:200]  # Sample every 2nd point
            for i in key_indices:
                landmark = results.face_landmarks.landmark[i]
                features[idx:idx+3] = [landmark.x, landmark.y, landmark.z]
                idx += 3
        else:
            idx += 600
        
        # Pose landmarks - upper body only (11 points * 3 = 33)
        if results.pose_landmarks:
            # Use only upper body: shoulders, elbows, wrists, nose, eyes, ears
            upper_body_indices = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
            for i in upper_body_indices:
                landmark = results.pose_landmarks.landmark[i]
                features[idx:idx+3] = [landmark.x, landmark.y, landmark.z]
                idx += 3
        else:
            idx += 39
        
        # Derived features (remaining dims up to 1536)
        # Hand-to-face distances, hand centroids, face orientation
        if results.left_hand_landmarks and results.face_landmarks:
            # Left hand centroid
            left_hand_x = np.mean([lm.x for lm in results.left_hand_landmarks.landmark])
            left_hand_y = np.mean([lm.y for lm in results.left_hand_landmarks.landmark])
            
            # Face center (nose)
            face_x = results.face_landmarks.landmark[1].x
            face_y = results.face_landmarks.landmark[1].y
            
            # Distance
            features[idx] = np.sqrt((left_hand_x - face_x)**2 + (left_hand_y - face_y)**2)
            idx += 1
        else:
            idx += 1
        
        if results.right_hand_landmarks and results.face_landmarks:
            right_hand_x = np.mean([lm.x for lm in results.right_hand_landmarks.landmark])
            right_hand_y = np.mean([lm.y for lm in results.right_hand_landmarks.landmark])
            
            face_x = results.face_landmarks.landmark[1].x
            face_y = results.face_landmarks.landmark[1].y
            
            features[idx] = np.sqrt((right_hand_x - face_x)**2 + (right_hand_y - face_y)**2)
            idx += 1
        else:
            idx += 1
        
        # Fill remaining with zeros if needed
        return features
    
    def forward(self, x):
        """
        Args:
            x: (B, T, C, H, W) - batch of sequences (normalized tensors)
        Returns:
            features: (B, T, 256) - geometric features per frame
        """
        B, T, C, H, W = x.shape
        device = x.device
        
        # Denormalize images for MediaPipe
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1).to(device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1).to(device)
        x_denorm = x * std + mean
        x_denorm = (x_denorm * 255).byte()
        
        # Extract features for each frame
        all_features = []
        
        for b in range(B):
            batch_features = []
            for t in range(T):
                # Convert to numpy (H, W, C)
                frame = x_denorm[b, t].permute(1, 2, 0).cpu().numpy()
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Extract landmarks
                features = self.extract_landmarks(frame_rgb)
                batch_features.append(features)
            
            all_features.append(batch_features)
        
        # Convert to tensor
        features_tensor = torch.tensor(all_features, dtype=torch.float32).to(device)  # (B, T, 1536)
        
        # Compress to 256-dim
        B, T, D = features_tensor.shape
        features_tensor = features_tensor.view(B * T, D)
        compressed = self.compress(features_tensor)  # (B*T, 256)
        compressed = compressed.view(B, T, self.feature_dim)
        
        return compressed


class YOLOPhoneDetector(nn.Module):
    """
    Detect phone using YOLO11n and extract object features
    Output: phone location, confidence, and derived geometric features
    """
    def __init__(self, model_path='yolo11n.pt'):
        super().__init__()
        
        # Load YOLO11n
        self.yolo = YOLO(model_path)
        
        # Phone class ID (typically 67 in COCO, but verify for your setup)
        self.phone_class_id = 67
        
        # Feature encoder: bounding box + confidence → 128-dim
        # Input: [x, y, w, h, conf, x_center, y_center, area, aspect_ratio, hand_dist_l, hand_dist_r] = 11 dims
        self.encoder = nn.Sequential(
            nn.Linear(11, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 128)
        )
        
        self.feature_dim = 128
    
    def detect_phone(self, frame):
        """
        Detect phone in single frame
        Args:
            frame: numpy array (H, W, 3)
        Returns:
            features: 11-dim feature vector
        """
        results = self.yolo(frame, verbose=False)
        
        # Initialize features
        features = np.zeros(11)
        
        # Find phone detection
        phone_detected = False
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls = int(box.cls[0])
                if cls == self.phone_class_id:
                    # Get bounding box (normalized to 0-1)
                    x1, y1, x2, y2 = box.xyxyn[0].cpu().numpy()
                    conf = float(box.conf[0])
                    
                    # Compute features
                    w = x2 - x1
                    h = y2 - y1
                    x_center = (x1 + x2) / 2
                    y_center = (y1 + y2) / 2
                    area = w * h
                    aspect_ratio = w / (h + 1e-6)
                    
                    features[0:4] = [x1, y1, w, h]
                    features[4] = conf
                    features[5:7] = [x_center, y_center]
                    features[7] = area
                    features[8] = aspect_ratio
                    
                    phone_detected = True
                    break
            if phone_detected:
                break
        
        # features[9:11] will be hand distances (computed later if needed)
        # For now, leave as zeros
        
        return features
    
    def forward(self, x):
        """
        Args:
            x: (B, T, C, H, W) - batch of sequences
        Returns:
            features: (B, T, 128) - phone detection features per frame
        """
        B, T, C, H, W = x.shape
        device = x.device
        
        # Denormalize images
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1).to(device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1).to(device)
        x_denorm = x * std + mean
        x_denorm = (x_denorm * 255).byte()
        
        # Extract features for each frame
        all_features = []
        
        for b in range(B):
            batch_features = []
            for t in range(T):
                # Convert to numpy
                frame = x_denorm[b, t].permute(1, 2, 0).cpu().numpy()
                
                # Detect phone
                features = self.detect_phone(frame)
                batch_features.append(features)
            
            all_features.append(batch_features)
        
        # Convert to tensor
        features_tensor = torch.tensor(all_features, dtype=torch.float32).to(device)  # (B, T, 11)
        
        # Encode to 128-dim
        B, T, D = features_tensor.shape
        features_tensor = features_tensor.view(B * T, D)
        encoded = self.encoder(features_tensor)  # (B*T, 128)
        encoded = encoded.view(B, T, self.feature_dim)
        
        return encoded


class BiLSTMTemporalModel(nn.Module):
    """
    Bi-directional LSTM for temporal modeling
    """
    def __init__(self, input_dim, hidden_dim, num_layers=2, dropout=0.3):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.output_dim = hidden_dim * 2  # Bidirectional
    
    def forward(self, x):
        """
        Args:
            x: (B, T, input_dim)
        Returns:
            output: (B, T, hidden_dim*2)
        """
        output, (hn, cn) = self.lstm(x)
        return output


class CrossModalAttention(nn.Module):
    """
    Multi-head attention for cross-modal fusion
    """
    def __init__(self, embed_dim, num_heads=4, dropout=0.1):
        super().__init__()
        
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """
        Args:
            x: (B, T, embed_dim)
        Returns:
            output: (B, T, embed_dim)
        """
        # Self-attention
        attn_output, _ = self.attention(x, x, x)
        
        # Residual connection and normalization
        x = self.norm(x + self.dropout(attn_output))
        
        return x


class TemporalAttentionPooling(nn.Module):
    """
    Attention-based pooling across temporal dimension
    Learns which frames are most important
    """
    def __init__(self, input_dim):
        super().__init__()
        
        self.attention_fc = nn.Linear(input_dim, 1)
    
    def forward(self, x):
        """
        Args:
            x: (B, T, D)
        Returns:
            pooled: (B, D)
        """
        # Compute attention weights
        attn_weights = self.attention_fc(x)  # (B, T, 1)
        attn_weights = torch.softmax(attn_weights, dim=1)  # (B, T, 1)
        
        # Weighted sum
        pooled = torch.sum(x * attn_weights, dim=1)  # (B, D)
        
        return pooled


class DriverDistractionModel(nn.Module):
    """
    Complete multi-modal driver distraction detection model
    Architecture: ConvNeXt + MediaPipe + YOLO → Bi-LSTMs → Cross-Modal Attention → Classification
    """
    def __init__(self, num_classes=4, freeze_backbone=False):
        super().__init__()
        
        logger.info("Initializing DriverDistractionModel")
        
        # Stream 1: ConvNeXt spatial features
        self.spatial_extractor = ConvNeXtSpatialExtractor(
            pretrained=True, 
            freeze_backbone=freeze_backbone
        )
        self.spatial_lstm = BiLSTMTemporalModel(
            input_dim=768,
            hidden_dim=256,
            num_layers=2,
            dropout=0.3
        )
        
        # Stream 2: MediaPipe geometric features
        self.geometric_extractor = MediaPipeGeometricExtractor()
        self.geometric_lstm = BiLSTMTemporalModel(
            input_dim=256,
            hidden_dim=128,
            num_layers=2,
            dropout=0.3
        )
        
        # Stream 3: YOLO phone detection features
        self.phone_detector = YOLOPhoneDetector(model_path='yolo11n.pt')
        self.phone_lstm = BiLSTMTemporalModel(
            input_dim=128,
            hidden_dim=64,
            num_layers=1,
            dropout=0.3
        )
        
        # Fusion
        fusion_dim = 512 + 256 + 128  # 896
        self.cross_modal_attention = CrossModalAttention(
            embed_dim=fusion_dim,
            num_heads=4,
            dropout=0.1
        )
        
        self.temporal_pooling = TemporalAttentionPooling(fusion_dim)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(fusion_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        logger.info("Model initialized successfully")
    
    def forward(self, x):
        """
        Args:
            x: (B, T, C, H, W) - batch of image sequences
        Returns:
            logits: (B, num_classes)
        """
        # Extract features from each stream
        spatial_features = self.spatial_extractor(x)  # (B, T, 768)
        geometric_features = self.geometric_extractor(x)  # (B, T, 256)
        phone_features = self.phone_detector(x)  # (B, T, 128)
        
        # Temporal modeling per stream
        spatial_temporal = self.spatial_lstm(spatial_features)  # (B, T, 512)
        geometric_temporal = self.geometric_lstm(geometric_features)  # (B, T, 256)
        phone_temporal = self.phone_lstm(phone_features)  # (B, T, 128)
        
        # Concatenate streams
        fused = torch.cat([spatial_temporal, geometric_temporal, phone_temporal], dim=-1)  # (B, T, 896)
        
        # Cross-modal attention
        fused = self.cross_modal_attention(fused)  # (B, T, 896)
        
        # Temporal attention pooling
        pooled = self.temporal_pooling(fused)  # (B, 896)
        
        # Classification
        logits = self.classifier(pooled)  # (B, num_classes)
        
        return logits
    
    def extract_features(self, x):
        """
        Extract features before classification (for visualization/analysis)
        """
        spatial_features = self.spatial_extractor(x)
        geometric_features = self.geometric_extractor(x)
        phone_features = self.phone_detector(x)
        
        spatial_temporal = self.spatial_lstm(spatial_features)
        geometric_temporal = self.geometric_lstm(geometric_features)
        phone_temporal = self.phone_lstm(phone_features)
        
        fused = torch.cat([spatial_temporal, geometric_temporal, phone_temporal], dim=-1)
        fused = self.cross_modal_attention(fused)
        pooled = self.temporal_pooling(fused)
        
        return {
            'spatial': spatial_features,
            'geometric': geometric_features,
            'phone': phone_features,
            'fused': pooled
        }


def count_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Test model
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Create model
    model = DriverDistractionModel(num_classes=4)
    
    # Test forward pass
    batch_size = 2
    seq_length = 30
    dummy_input = torch.randn(batch_size, seq_length, 3, 224, 224)
    
    logger.info(f"Input shape: {dummy_input.shape}")
    
    with torch.no_grad():
        output = model(dummy_input)
    
    logger.info(f"Output shape: {output.shape}")
    logger.info(f"Total parameters: {count_parameters(model):,}")
    
    # Test feature extraction
    features = model.extract_features(dummy_input)
    logger.info(f"Spatial features shape: {features['spatial'].shape}")
    logger.info(f"Geometric features shape: {features['geometric'].shape}")
    logger.info(f"Phone features shape: {features['phone'].shape}")
    logger.info(f"Fused features shape: {features['fused'].shape}")