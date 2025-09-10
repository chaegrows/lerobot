"""Enhanced Action Chunking Transformer Policy

This module provides an enhanced version of the ACT policy with improved
vision backbone support for better fine-grained feature detection.
"""

from .configuration_act_enhanced import ACTEnhancedConfig
from .modeling_act_enhanced import ACTEnhancedPolicy, ACTEnhanced

__all__ = ["ACTEnhancedConfig", "ACTEnhancedPolicy", "ACTEnhanced"]
