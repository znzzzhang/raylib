"""
数据验证器
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from datetime import datetime

logger = logging.getLogger(__name__)


class DataValidator:
    """数据验证器"""
    
    def __init__(self):
        self.validation_rules = {
            'rgb': self._validate_rgb_data,
            'depth': self._validate_depth_data,
            'imu': self._validate_imu_data,
            'lidar': self._validate_lidar_data
        }
        
    async def validate_frame_data(self, frame_data: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """验证帧数据"""
        errors = []
        
        for modality, data in frame_data.items():
            if modality in self.validation_rules:
                is_valid, modality_errors = await self.validation_rules[modality](data)
                if not is_valid:
                    errors.extend([f"{modality}: {error}" for error in modality_errors])
            else:
                errors.append(f"Unknown modality: {modality}")
                
        return len(errors) == 0, errors
        
    async def _validate_rgb_data(self, data: np.ndarray) -> Tuple[bool, List[str]]:
        """验证RGB数据"""
        errors = []
        
        # 检查数据类型
        if not isinstance(data, np.ndarray):
            errors.append("Data must be numpy array")
            return False, errors
            
        # 检查维度
        if len(data.shape) != 3:
            errors.append(f"RGB data must be 3D, got {len(data.shape)}D")
            
        # 检查通道数
        if len(data.shape) == 3 and data.shape[2] != 3:
            errors.append(f"RGB data must have 3 channels, got {data.shape[2]}")
            
        # 检查数据类型
        if data.dtype != np.uint8:
            errors.append(f"RGB data must be uint8, got {data.dtype}")
            
        # 检查数值范围
        if data.dtype == np.uint8:
            if np.min(data) < 0 or np.max(data) > 255:
                errors.append("RGB values must be in range [0, 255]")
                
        # 检查图像尺寸
        if len(data.shape) >= 2:
            height, width = data.shape[:2]
            if height < 32 or width < 32:
                errors.append(f"Image too small: {width}x{height}")
            if height > 4096 or width > 4096:
                errors.append(f"Image too large: {width}x{height}")
                
        return len(errors) == 0, errors
        
    async def _validate_depth_data(self, data: np.ndarray) -> Tuple[bool, List[str]]:
        """验证深度数据"""
        errors = []
        
        # 检查数据类型
        if not isinstance(data, np.ndarray):
            errors.append("Data must be numpy array")
            return False, errors
            
        # 检查维度
        if len(data.shape) != 2:
            errors.append(f"Depth data must be 2D, got {len(data.shape)}D")
            
        # 检查数据类型
        if data.dtype not in [np.uint16, np.float32, np.float64]:
            errors.append(f"Depth data must be uint16, float32, or float64, got {data.dtype}")
            
        # 检查数值范围
        if data.dtype == np.uint16:
            if np.min(data) < 0 or np.max(data) > 65535:
                errors.append("Depth values must be in range [0, 65535]")
        else:
            if np.any(np.isnan(data)):
                errors.append("Depth data contains NaN values")
            if np.any(np.isinf(data)):
                errors.append("Depth data contains infinite values")
                
        # 检查图像尺寸
        height, width = data.shape
        if height < 32 or width < 32:
            errors.append(f"Depth image too small: {width}x{height}")
        if height > 2048 or width > 2048:
            errors.append(f"Depth image too large: {width}x{height}")
            
        return len(errors) == 0, errors
        
    async def _validate_imu_data(self, data: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """验证IMU数据"""
        errors = []
        
        # 检查数据类型
        if not isinstance(data, dict):
            errors.append("IMU data must be dictionary")
            return False, errors
            
        # 检查必需字段
        required_fields = ['acceleration', 'gyroscope', 'magnetometer']
        for field in required_fields:
            if field not in data:
                errors.append(f"Missing required field: {field}")
            elif not isinstance(data[field], (list, np.ndarray)):
                errors.append(f"Field {field} must be list or array")
            elif len(data[field]) != 3:
                errors.append(f"Field {field} must have 3 elements")
                
        # 检查数值范围
        for field in required_fields:
            if field in data and isinstance(data[field], (list, np.ndarray)) and len(data[field]) == 3:
                values = np.array(data[field])
                if np.any(np.isnan(values)):
                    errors.append(f"Field {field} contains NaN values")
                if np.any(np.isinf(values)):
                    errors.append(f"Field {field} contains infinite values")
                    
        return len(errors) == 0, errors
        
    async def _validate_lidar_data(self, data: np.ndarray) -> Tuple[bool, List[str]]:
        """验证LiDAR数据"""
        errors = []
        
        # 检查数据类型
        if not isinstance(data, np.ndarray):
            errors.append("Data must be numpy array")
            return False, errors
            
        # 检查维度
        if len(data.shape) != 2:
            errors.append(f"LiDAR data must be 2D, got {len(data.shape)}D")
            
        # 检查列数
        if len(data.shape) == 2 and data.shape[1] < 3:
            errors.append(f"LiDAR data must have at least 3 columns (x,y,z), got {data.shape[1]}")
            
        # 检查数据类型
        if data.dtype not in [np.float32, np.float64]:
            errors.append(f"LiDAR data must be float32 or float64, got {data.dtype}")
            
        # 检查数值范围
        if np.any(np.isnan(data)):
            errors.append("LiDAR data contains NaN values")
        if np.any(np.isinf(data)):
            errors.append("LiDAR data contains infinite values")
            
        # 检查点云大小
        if len(data) == 0:
            errors.append("LiDAR data is empty")
        elif len(data) > 1000000:  # 100万个点
            errors.append(f"LiDAR data too large: {len(data)} points")
            
        return len(errors) == 0, errors
        
    async def validate_metadata(self, metadata: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """验证元数据"""
        errors = []
        
        # 检查必需字段
        required_fields = ['timestamp', 'modalities']
        for field in required_fields:
            if field not in metadata:
                errors.append(f"Missing required metadata field: {field}")
                
        # 检查时间戳
        if 'timestamp' in metadata:
            if not isinstance(metadata['timestamp'], datetime):
                errors.append("Timestamp must be datetime object")
                
        # 检查模态列表
        if 'modalities' in metadata:
            if not isinstance(metadata['modalities'], list):
                errors.append("Modalities must be list")
            else:
                valid_modalities = ['rgb', 'depth', 'imu', 'lidar']
                for modality in metadata['modalities']:
                    if modality not in valid_modalities:
                        errors.append(f"Invalid modality: {modality}")
                        
        return len(errors) == 0, errors
        
    async def validate_session_data(self, session_data: List[Dict[str, Any]]) -> Tuple[bool, List[str]]:
        """验证会话数据"""
        errors = []
        
        if not session_data:
            errors.append("Session data is empty")
            return False, errors
            
        # 检查数据一致性
        first_modalities = set(session_data[0].get('modalities', []))
        for i, frame in enumerate(session_data[1:], 1):
            frame_modalities = set(frame.get('modalities', []))
            if frame_modalities != first_modalities:
                errors.append(f"Frame {i} has different modalities: {frame_modalities}")
                
        # 检查时间序列
        timestamps = []
        for frame in session_data:
            if 'timestamp' in frame and isinstance(frame['timestamp'], datetime):
                timestamps.append(frame['timestamp'])
                
        if len(timestamps) > 1:
            # 检查时间顺序
            for i in range(1, len(timestamps)):
                if timestamps[i] <= timestamps[i-1]:
                    errors.append(f"Frame {i} timestamp is not after previous frame")
                    
        return len(errors) == 0, errors
        
    async def validate_label_data(self, label_data: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """验证标签数据"""
        errors = []
        
        # 检查必需字段
        required_fields = ['type', 'category', 'value']
        for field in required_fields:
            if field not in label_data:
                errors.append(f"Missing required label field: {field}")
                
        # 检查标签类型
        if 'type' in label_data:
            valid_types = ['frame_level', 'object_level', 'behavior_level', 'scene_level', 'temporal_level']
            if label_data['type'] not in valid_types:
                errors.append(f"Invalid label type: {label_data['type']}")
                
        # 检查置信度
        if 'confidence' in label_data:
            confidence = label_data['confidence']
            if not isinstance(confidence, (int, float)):
                errors.append("Confidence must be number")
            elif confidence < 0 or confidence > 1:
                errors.append("Confidence must be in range [0, 1]")
                
        return len(errors) == 0, errors