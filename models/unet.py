"""
Original U-Net Architectures

This module contains the original U-Net and U-Net with Attention Gates.
These models are kept for comparison purposes.
For production use, prefer the EfficientNet-based U-Net in efficientnet_unet.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import uuid

# ============================================================================
# BUILDING BLOCKS
# ============================================================================

class ConvBlock(nn.Module):
    """
    Convolutional block: Conv2D -> BatchNorm -> ReLU -> Conv2D -> BatchNorm -> ReLU
    
    This is the standard building block used in U-Net architectures.
    """
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.conv(x)


class EncoderBlock(nn.Module):
    """
    Encoder block: ConvBlock -> MaxPooling
    
    Returns both the convolution output (for skip connections) 
    and the pooled output (for next encoder stage).
    """
    def __init__(self, in_channels, out_channels):
        super(EncoderBlock, self).__init__()
        
        self.conv = ConvBlock(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
    
    def forward(self, x):
        """
        Args:
            x: Input tensor
        
        Returns:
            skip: Output before pooling (for skip connection)
            pooled: Output after pooling (for next stage)
        """
        skip = self.conv(x)
        pooled = self.pool(skip)
        return skip, pooled


class DecoderBlock(nn.Module):
    """
    Decoder block: TransposeConv (upsample) -> Concatenate -> ConvBlock
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        type: 'normal' or 'attention' (for attention gate version)
    """
    def __init__(self, in_channels, out_channels, type='normal'):
        super(DecoderBlock, self).__init__()
        
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        
        if type == 'normal':
            self.conv = ConvBlock(in_channels, out_channels)
        elif type == 'attention':
            # Simplified conv for attention version
            self.conv = nn.Sequential(
                nn.Conv2d(out_channels * 2, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
    
    def forward(self, x, skip):
        """
        Args:
            x: Input from previous decoder stage
            skip: Skip connection from corresponding encoder stage
        
        Returns:
            Output tensor after upsampling, concatenation, and convolution
        """
        # Upsample
        x = self.up(x)
        
        # Handle size mismatch due to odd dimensions
        h_diff = skip.size()[2] - x.size()[2]
        w_diff = skip.size()[3] - x.size()[3]
        
        if h_diff > 0:
            x = F.pad(x, (0, 0, 0, h_diff))
        elif h_diff < 0:
            skip = F.pad(skip, (0, 0, 0, -h_diff))
        
        if w_diff > 0:
            x = F.pad(x, (0, w_diff, 0, 0))
        elif w_diff < 0:
            skip = F.pad(skip, (0, -w_diff, 0, 0))
        
        # Concatenate skip connection
        x = torch.cat([x, skip], dim=1)
        
        # Convolution
        return self.conv(x)


class AttentionGate(nn.Module):
    """
    Attention Gate module for focusing on relevant features.
    
    This module learns to suppress irrelevant regions and highlight
    salient features useful for the task.
    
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
        # Transform gating signal and upsample to match x dimensions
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
# U-NET MODELS
# ============================================================================

class UNET(nn.Module):
    """
    Basic U-Net architecture for image segmentation.
    
    This is the standard U-Net without attention mechanisms.
    Architecture: 5 encoder blocks, bottleneck, 4 decoder blocks
    
    Args:
        num_classes: Number of output classes (1 for binary segmentation)
    """
    def __init__(self, num_classes):
        super(UNET, self).__init__()
        self.uid = uuid.uuid4().hex[:8]  # Unique identifier
        
        # Encoder path
        self.encoder1 = EncoderBlock(3, 64)
        self.encoder2 = EncoderBlock(64, 128)
        self.encoder3 = EncoderBlock(128, 256)
        self.encoder4 = EncoderBlock(256, 512)
        
        # Bottleneck
        self.center = ConvBlock(512, 1024)
        
        # Decoder path
        self.decoder4 = DecoderBlock(1024, 512)
        self.decoder3 = DecoderBlock(512, 256)
        self.decoder2 = DecoderBlock(256, 128)
        self.decoder1 = DecoderBlock(128, 64)
        
        # Output layer
        self.output = nn.Conv2d(64, num_classes, kernel_size=1)
    
    def forward(self, x):
        """
        Args:
            x: Input image tensor [B, 3, H, W]
        
        Returns:
            Output segmentation map [B, num_classes, H, W]
        """
        # Encoder
        e1, p1 = self.encoder1(x)
        e2, p2 = self.encoder2(p1)
        e3, p3 = self.encoder3(p2)
        e4, p4 = self.encoder4(p3)
        
        # Bottleneck
        c = self.center(p4)
        
        # Decoder with skip connections
        d4 = self.decoder4(c, e4)
        d3 = self.decoder3(d4, e3)
        d2 = self.decoder2(d3, e2)
        d1 = self.decoder1(d2, e1)
        
        # Output
        return self.output(d1)


class UNETWithAttention(nn.Module):
    """
    U-Net with Attention Gates for improved segmentation.
    
    Attention gates help the model focus on target structures and suppress
    irrelevant regions in the input image.
    
    Architecture: Same as basic U-Net but with attention gates before each
    skip connection in the decoder path.
    
    Args:
        num_classes: Number of output classes (1 for binary segmentation)
    """
    def __init__(self, num_classes):
        super(UNETWithAttention, self).__init__()
        self.num_classes = num_classes
        self.uid = uuid.uuid4().hex[:8]  # Unique identifier
        
        # Encoder path
        self.encoder1 = EncoderBlock(3, 64)
        self.encoder2 = EncoderBlock(64, 128)
        self.encoder3 = EncoderBlock(128, 256)
        self.encoder4 = EncoderBlock(256, 512)
        
        # Bottleneck
        self.middle = ConvBlock(512, 1024)
        
        # Attention gates (before skip connections)
        self.attention4 = AttentionGate(1024, 512, 256)
        self.attention3 = AttentionGate(512, 256, 128)
        self.attention2 = AttentionGate(256, 128, 64)
        self.attention1 = AttentionGate(128, 64, 32)
        
        # Decoder path
        self.decoder4 = DecoderBlock(1024, 512, 'attention')
        self.decoder3 = DecoderBlock(512, 256, 'attention')
        self.decoder2 = DecoderBlock(256, 128, 'attention')
        self.decoder1 = DecoderBlock(128, 64, 'attention')
        
        # Output layer
        self.final = nn.Conv2d(64, self.num_classes, kernel_size=1)
    
    def forward(self, x):
        """
        Args:
            x: Input image tensor [B, 3, H, W]
        
        Returns:
            Output segmentation map [B, num_classes, H, W]
        """
        # Encoder
        e1, p1 = self.encoder1(x)
        e2, p2 = self.encoder2(p1)
        e3, p3 = self.encoder3(p2)
        e4, p4 = self.encoder4(p3)
        
        # Bottleneck
        c = self.middle(p4)
        
        # Decoder with attention-gated skip connections
        d4 = self.decoder4(c, self.attention4(c, e4))
        d3 = self.decoder3(d4, self.attention3(d4, e3))
        d2 = self.decoder2(d3, self.attention2(d3, e2))
        d1 = self.decoder1(d2, self.attention1(d2, e1))
        
        # Output
        return self.final(d1)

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
    print(f"Input size: {input_size}")
    
    # Test forward pass
    x = torch.randn(1, *input_size)
    with torch.no_grad():
        output = model(x)
    print(f"Output size: {tuple(output.shape)}")
    print("=" * 80)

if __name__ == "__main__":
    # Test the models
    print("Testing UNET...")
    unet = UNET(num_classes=1)
    print_model_summary(unet)
    
    print("\nTesting UNETWithAttention...")
    unet_att = UNETWithAttention(num_classes=1)
    print_model_summary(unet_att)