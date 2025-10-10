"""
EfficientNet-based U-Net Architectures (PRIMARY MODELS)

This module contains EfficientNet-B2 encoder based U-Net architectures with attention gates.
These are the primary models for production use in arteriolar hyalinosis segmentation.

Models:
    - EfficientNetB2UNetAttention: Full model with all attention gates (RECOMMENDED)
    - EfficientNetB2UNetLight: Lighter variant with fewer attention gates (faster training)

The EfficientNet encoder provides better feature extraction compared to standard U-Net,
leading to improved segmentation performance.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import uuid
import timm

# ============================================================================
# ATTENTION GATE
# ============================================================================

class AttentionGate(nn.Module):
    """
    Attention Gate module for focusing on relevant features.
    
    This module learns to suppress irrelevant regions and highlight
    salient features useful for segmentation.
    
    Args:
        F_g: Number of channels in gating signal (from decoder)
        F_l: Number of channels in input feature map (from encoder)
        F_int: Number of intermediate channels
    """
    def __init__(self, F_g, F_l, F_int):
        super(AttentionGate, self).__init__()
        
        # Transform gating signal
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        # Transform input feature map
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        # Generate attention coefficients
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
    
    def forward(self, g, x):
        """
        Args:
            g: Gating signal from decoder (coarser scale)
            x: Input feature map from encoder (finer scale)
        
        Returns:
            Attention-weighted feature map
        """
        # Transform and upsample gating signal to match x dimensions
        g1 = self.W_g(g)
        g1 = F.interpolate(g1, size=x.size()[2:], mode='bilinear', align_corners=True)
        
        # Transform input
        x1 = self.W_x(x)
        
        # Combine and generate attention map
        psi = F.relu(g1 + x1, inplace=True)
        psi = self.psi(psi)
        
        # Apply attention
        return x * psi

# ============================================================================
# DECODER BLOCK
# ============================================================================

class DecoderBlock(nn.Module):
    """
    Decoder block with upsampling and convolutions.
    
    This block upsamples the input, concatenates with skip connection,
    and applies convolutions. Optionally applies attention gate to skip connection.
    
    Args:
        in_channels: Number of input channels
        skip_channels: Number of channels in skip connection
        out_channels: Number of output channels
        use_attention: Whether to use attention gate (deprecated, handled externally)
    """
    def __init__(self, in_channels, skip_channels, out_channels, use_attention=True):
        super(DecoderBlock, self).__init__()
        
        self.use_attention = use_attention
        
        # Upsample via transposed convolution
        self.upconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        
        # Convolutions after concatenation
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x, skip):
        """
        Args:
            x: Input from previous decoder stage
            skip: Skip connection from encoder (possibly attention-weighted)
        
        Returns:
            Output tensor after upsampling, concatenation, and convolution
        """
        # Upsample
        x = self.upconv(x)
        
        # Handle size mismatch (in case of odd dimensions)
        if x.size()[2:] != skip.size()[2:]:
            x = F.interpolate(x, size=skip.size()[2:], mode='bilinear', align_corners=True)
        
        # Concatenate with skip connection
        x = torch.cat([x, skip], dim=1)
        
        # Apply convolutions
        x = self.conv(x)
        return x

# ============================================================================
# EFFICIENTNET-B2 U-NET WITH FULL ATTENTION (PRIMARY MODEL)
# ============================================================================

class EfficientNetB2UNetAttention(nn.Module):
    """
    U-Net with EfficientNet-B2 encoder and Attention gates.
    
    This is the PRIMARY MODEL for arteriolar hyalinosis segmentation.
    
    Architecture:
        - Encoder: Pretrained EfficientNet-B2 (5 stages with channels: [16, 24, 48, 120, 352])
        - Bridge: Bottleneck layer with 512 channels
        - Decoder: 4 decoder blocks with attention gates
        - Output: 1x1 convolution for final segmentation map
    
    Features:
        - Pretrained ImageNet weights for better feature extraction
        - Attention gates at all decoder stages for precise localization
        - Skip connections for preserving spatial information
    
    Args:
        num_classes: Number of output classes (default: 1 for binary segmentation)
        pretrained: Whether to use pretrained encoder weights (default: True)
    """
    def __init__(self, num_classes=1, pretrained=True):
        super(EfficientNetB2UNetAttention, self).__init__()
        self.uid = uuid.uuid4().hex[:8]  # Unique identifier
        self.num_classes = num_classes
        
        # Load pretrained EfficientNet-B2 as encoder
        # features_only=True returns intermediate feature maps
        self.encoder = timm.create_model(
            'efficientnet_b2', 
            pretrained=pretrained, 
            features_only=True
        )
        
        # EfficientNet-B2 feature channels at different stages
        # Stage 0: 16, Stage 1: 24, Stage 2: 48, Stage 3: 120, Stage 4: 352
        encoder_channels = self.encoder.feature_info.channels()
        
        # Bridge/Bottleneck - transform deepest features
        self.bridge = nn.Sequential(
            nn.Conv2d(encoder_channels[-1], 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        
        # Attention gates - applied to skip connections
        self.attention4 = AttentionGate(512, encoder_channels[-1], 256)  # 512 -> 352 -> 256
        self.attention3 = AttentionGate(256, encoder_channels[-2], 128)  # 256 -> 120 -> 128
        self.attention2 = AttentionGate(128, encoder_channels[-3], 64)   # 128 -> 48 -> 64
        self.attention1 = AttentionGate(64, encoder_channels[-4], 32)    # 64 -> 24 -> 32
        
        # Decoder blocks
        self.decoder4 = DecoderBlock(512, encoder_channels[-1], 256, use_attention=False)
        self.decoder3 = DecoderBlock(256, encoder_channels[-2], 128, use_attention=False)
        self.decoder2 = DecoderBlock(128, encoder_channels[-3], 64, use_attention=False)
        self.decoder1 = DecoderBlock(64, encoder_channels[-4], 32, use_attention=False)
        
        # Final output layer
        self.final_conv = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, kernel_size=1)
        )
    
    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x: Input image tensor [B, 3, H, W]
        
        Returns:
            Output segmentation logits [B, num_classes, H, W]
        """
        input_size = x.size()[2:]
        
        # Encoder - extract multi-scale features
        features = self.encoder(x)
        # features = [f0, f1, f2, f3, f4] with channels [16, 24, 48, 120, 352]
        
        # Bridge
        bridge = self.bridge(features[-1])
        
        # Decoder with attention-gated skip connections
        # Apply attention gate to skip connection, then pass to decoder
        d4 = self.decoder4(bridge, self.attention4(bridge, features[-1]))
        d3 = self.decoder3(d4, self.attention3(d4, features[-2]))
        d2 = self.decoder2(d3, self.attention2(d3, features[-3]))
        d1 = self.decoder1(d2, self.attention1(d2, features[-4]))
        
        # Final output
        output = self.final_conv(d1)
        
        # Ensure output matches input size (handle any rounding issues)
        if output.size()[2:] != input_size:
            output = F.interpolate(output, size=input_size, mode='bilinear', align_corners=True)
        
        return output

# ============================================================================
# EFFICIENTNET-B2 U-NET LIGHT (FASTER ALTERNATIVE)
# ============================================================================

class EfficientNetB2UNetLight(nn.Module):
    """
    Lighter U-Net with EfficientNet-B2 encoder (fewer attention gates).
    
    This is a FASTER alternative to the full model, using attention gates
    only in the deeper layers. Use this for faster training or when
    computational resources are limited.
    
    Architecture:
        - Same encoder as full model
        - Attention gates only in decoder stages 4 and 3 (deeper layers)
        - No attention in stages 2 and 1
    
    Args:
        num_classes: Number of output classes (default: 1 for binary segmentation)
        pretrained: Whether to use pretrained encoder weights (default: True)
    """
    def __init__(self, num_classes=1, pretrained=True):
        super(EfficientNetB2UNetLight, self).__init__()
        self.uid = uuid.uuid4().hex[:8]
        self.num_classes = num_classes
        
        # Encoder
        self.encoder = timm.create_model(
            'efficientnet_b2',
            pretrained=pretrained,
            features_only=True
        )
        encoder_channels = self.encoder.feature_info.channels()
        
        # Bridge
        self.bridge = nn.Sequential(
            nn.Conv2d(encoder_channels[-1], 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        
        # Attention gates - ONLY in deeper layers (4 and 3)
        self.attention4 = AttentionGate(512, encoder_channels[-1], 256)
        self.attention3 = AttentionGate(256, encoder_channels[-2], 128)
        # No attention in stages 2 and 1 for faster training
        
        # Decoder blocks
        self.decoder4 = DecoderBlock(512, encoder_channels[-1], 256, use_attention=False)
        self.decoder3 = DecoderBlock(256, encoder_channels[-2], 128, use_attention=False)
        self.decoder2 = DecoderBlock(128, encoder_channels[-3], 64, use_attention=False)
        self.decoder1 = DecoderBlock(64, encoder_channels[-4], 32, use_attention=False)
        
        # Final output layer
        self.final_conv = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, kernel_size=1)
        )
    
    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x: Input image tensor [B, 3, H, W]
        
        Returns:
            Output segmentation logits [B, num_classes, H, W]
        """
        input_size = x.size()[2:]
        
        # Encoder
        features = self.encoder(x)
        
        # Bridge
        bridge = self.bridge(features[-1])
        
        # Decoder with attention only in deeper stages
        d4 = self.decoder4(bridge, self.attention4(bridge, features[-1]))
        d3 = self.decoder3(d4, self.attention3(d4, features[-2]))
        d2 = self.decoder2(d3, features[-3])  # No attention
        d1 = self.decoder1(d2, features[-4])  # No attention
        
        # Final output
        output = self.final_conv(d1)
        
        # Ensure output matches input size
        if output.size()[2:] != input_size:
            output = F.interpolate(output, size=input_size, mode='bilinear', align_corners=True)
        
        return output

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def count_parameters(model):
    """
    Count the number of trainable parameters in a model.
    
    Args:
        model: PyTorch model
    
    Returns:
        int: Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model, input_size=(3, 800, 800)):
    """
    Print a summary of the model architecture.
    
    Args:
        model: PyTorch model
        input_size: Input tensor size (C, H, W)
    """
    print("=" * 80)
    print(f"MODEL SUMMARY: {model.__class__.__name__}")
    print("=" * 80)
    print(f"Model UID: {model.uid}")
    print(f"Total parameters: {count_parameters(model):,}")
    print(f"Trainable parameters: {count_parameters(model):,}")
    print(f"Input size: {input_size}")
    
    # Test forward pass
    device = next(model.parameters()).device
    x = torch.randn(1, *input_size).to(device)
    with torch.no_grad():
        output = model(x)
    print(f"Output size: {tuple(output.shape)}")
    print("=" * 80)


if __name__ == "__main__":
    # Test the models
    print("Testing EfficientNetB2UNetAttention...")
    model_full = EfficientNetB2UNetAttention(num_classes=1, pretrained=False)
    print_model_summary(model_full)