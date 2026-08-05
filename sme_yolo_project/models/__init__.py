# SME-YOLO: Small-target Multi-scale Enhanced YOLO
# Complete project for training and C++ deployment

from .sme_modules import NWDLoss, EUCB, MSFA, MSFADownsample
from .model import SMEYOLO

__all__ = ["NWDLoss", "EUCB", "MSFA", "MSFADownsample", "SMEYOLO"]
__version__ = "1.0.0"
