#!/usr/bin/env python

# Copyright 2024 Tony Z. Zhao and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Enhanced Action Chunking Transformer Configuration

This configuration extends the original ACT with enhanced vision backbone support
for better fine-grained feature detection, particularly useful for tasks like
flower thinning that require attention to small details.
"""

from dataclasses import dataclass
from typing import Any

from lerobot.common.policies.act.configuration_act import ACTConfig


@dataclass
class ACTEnhancedConfig(ACTConfig):
    """
    Enhanced ACT configuration with improved vision backbone support.
    
    Key enhancements:
    - Multi-layer feature extraction from ResNet backbone
    - Support for different ResNet variants (ResNet18, ResNet50, ResNet101)
    - Enhanced image augmentation pipeline
    - Better fine-grained feature detection capabilities
    """
    
    # Enhanced vision backbone settings
    use_multi_layer_features: bool = True
    """Whether to use multi-layer feature extraction from the backbone."""
    
    feature_fusion_method: str = "add"  # "add", "concat", "attention"
    """Method to fuse features from different layers."""
    
    # Enhanced augmentation settings
    use_enhanced_augmentation: bool = True
    """Whether to use enhanced image augmentation pipeline."""
    
    crop_size: int = 448
    """Size for random resized crop (higher resolution for fine details)."""
    
    rotation_degrees: int = 15
    """Maximum rotation degrees for augmentation."""
    
    # Multi-scale feature processing
    use_feature_pyramid: bool = False
    """Whether to use feature pyramid network style processing."""
    
    def __post_init__(self):
        super().__post_init__()
        
        # Validate enhanced settings
        if self.feature_fusion_method not in ["add", "concat", "attention"]:
            raise ValueError(
                f"feature_fusion_method must be one of ['add', 'concat', 'attention'], "
                f"got {self.feature_fusion_method}"
            )
        
        if self.crop_size < 224:
            raise ValueError(f"crop_size must be at least 224, got {self.crop_size}")
        
        if self.rotation_degrees < 0 or self.rotation_degrees > 45:
            raise ValueError(f"rotation_degrees must be between 0 and 45, got {self.rotation_degrees}")
