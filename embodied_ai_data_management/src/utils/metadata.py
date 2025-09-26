"""
元数据提取器
"""

import asyncio
import logging
from typing import Dict, Any, Optional, List
from datetime import datetime
import numpy as np
import cv2
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ImageMetadata:
    """图像元数据"""
    width: int
    height: int
    channels: int
    dtype: str
    mean_intensity: float
    std_intensity: float
    dominant_colors: List[tuple]
    blur_score: float
    brightness: float
    contrast: float


@dataclass
class DepthMetadata:
    """深度图元数据"""
    width: int
    height: int
    min_depth: float
    max_depth: float
    mean_depth: float
    valid_pixel_ratio: float


@dataclass
class IMUMetadata:
    """IMU元数据"""
    acceleration_norm: float
    gyroscope_norm: float
    magnetometer_norm: float
    motion_detected: bool


class MetadataExtractor:
    """元数据提取器"""
    
    def __init__(self):
        self.frame_count = 0
        
    async def extract(self, frame_data: Dict[str, Any]) -> Dict[str, Any]:
        """提取帧元数据"""
        metadata = {
            'timestamp': datetime.now(),
            'frame_index': self.frame_count,
            'modalities': list(frame_data.keys()),
            'extraction_time': datetime.now()
        }
        
        # 为每种模态提取特定元数据
        for modality, data in frame_data.items():
            if modality == "rgb":
                metadata['rgb'] = await self._extract_image_metadata(data)
            elif modality == "depth":
                metadata['depth'] = await self._extract_depth_metadata(data)
            elif modality == "imu":
                metadata['imu'] = await self._extract_imu_metadata(data)
            elif modality == "lidar":
                metadata['lidar'] = await self._extract_lidar_metadata(data)
                
        self.frame_count += 1
        return metadata
        
    async def _extract_image_metadata(self, image: np.ndarray) -> Dict[str, Any]:
        """提取图像元数据"""
        try:
            # 基本属性
            height, width = image.shape[:2]
            channels = image.shape[2] if len(image.shape) == 3 else 1
            
            # 统计信息
            mean_intensity = np.mean(image)
            std_intensity = np.std(image)
            
            # 模糊度检测
            blur_score = cv2.Laplacian(image, cv2.CV_64F).var()
            
            # 亮度和对比度
            brightness = np.mean(image)
            contrast = np.std(image)
            
            # 主色调提取（简化版）
            dominant_colors = await self._extract_dominant_colors(image)
            
            return {
                'width': width,
                'height': height,
                'channels': channels,
                'dtype': str(image.dtype),
                'mean_intensity': float(mean_intensity),
                'std_intensity': float(std_intensity),
                'blur_score': float(blur_score),
                'brightness': float(brightness),
                'contrast': float(contrast),
                'dominant_colors': dominant_colors
            }
            
        except Exception as e:
            logger.warning(f"Failed to extract image metadata: {e}")
            return {}
            
    async def _extract_depth_metadata(self, depth: np.ndarray) -> Dict[str, Any]:
        """提取深度图元数据"""
        try:
            # 基本属性
            height, width = depth.shape
            
            # 深度统计
            valid_mask = depth > 0
            valid_pixels = np.sum(valid_mask)
            total_pixels = depth.size
            valid_ratio = valid_pixels / total_pixels if total_pixels > 0 else 0
            
            if valid_pixels > 0:
                valid_depths = depth[valid_mask]
                min_depth = float(np.min(valid_depths))
                max_depth = float(np.max(valid_depths))
                mean_depth = float(np.mean(valid_depths))
            else:
                min_depth = max_depth = mean_depth = 0.0
                
            return {
                'width': width,
                'height': height,
                'min_depth': min_depth,
                'max_depth': max_depth,
                'mean_depth': mean_depth,
                'valid_pixel_ratio': float(valid_ratio)
            }
            
        except Exception as e:
            logger.warning(f"Failed to extract depth metadata: {e}")
            return {}
            
    async def _extract_imu_metadata(self, imu_data: Dict[str, Any]) -> Dict[str, Any]:
        """提取IMU元数据"""
        try:
            # 计算各传感器的模长
            acc_norm = np.linalg.norm(imu_data.get('acceleration', [0, 0, 0]))
            gyro_norm = np.linalg.norm(imu_data.get('gyroscope', [0, 0, 0]))
            mag_norm = np.linalg.norm(imu_data.get('magnetometer', [0, 0, 0]))
            
            # 运动检测（基于加速度和陀螺仪）
            motion_threshold = 0.1
            motion_detected = acc_norm > motion_threshold or gyro_norm > motion_threshold
            
            return {
                'acceleration_norm': float(acc_norm),
                'gyroscope_norm': float(gyro_norm),
                'magnetometer_norm': float(mag_norm),
                'motion_detected': motion_detected
            }
            
        except Exception as e:
            logger.warning(f"Failed to extract IMU metadata: {e}")
            return {}
            
    async def _extract_lidar_metadata(self, point_cloud: np.ndarray) -> Dict[str, Any]:
        """提取LiDAR元数据"""
        try:
            if len(point_cloud) == 0:
                return {
                    'point_count': 0,
                    'bounding_box': [0, 0, 0, 0, 0, 0],
                    'density': 0.0
                }
                
            # 点云统计
            point_count = len(point_cloud)
            
            # 边界框
            min_coords = np.min(point_cloud, axis=0)
            max_coords = np.max(point_cloud, axis=0)
            bounding_box = np.concatenate([min_coords, max_coords]).tolist()
            
            # 密度估算（简化）
            volume = np.prod(max_coords - min_coords)
            density = point_count / volume if volume > 0 else 0
            
            return {
                'point_count': point_count,
                'bounding_box': bounding_box,
                'density': float(density)
            }
            
        except Exception as e:
            logger.warning(f"Failed to extract LiDAR metadata: {e}")
            return {}
            
    async def _extract_dominant_colors(self, image: np.ndarray, k: int = 5) -> List[tuple]:
        """提取主色调（简化版K-means）"""
        try:
            # 重塑图像数据
            data = image.reshape((-1, 3))
            
            # 随机采样以减少计算量
            if len(data) > 1000:
                indices = np.random.choice(len(data), 1000, replace=False)
                data = data[indices]
                
            # 简化的聚类（实际应用中应使用sklearn的KMeans）
            # 这里使用简化的方法：按颜色空间分块
            bins = 8
            hist, _ = np.histogramdd(data, bins=[bins, bins, bins])
            
            # 找到最频繁的颜色
            flat_hist = hist.flatten()
            top_indices = np.argsort(flat_hist)[-k:][::-1]
            
            dominant_colors = []
            for idx in top_indices:
                if flat_hist[idx] > 0:
                    # 将索引转换回RGB值
                    r_idx = (idx // (bins * bins)) % bins
                    g_idx = (idx // bins) % bins
                    b_idx = idx % bins
                    
                    r = int((r_idx + 0.5) * 256 / bins)
                    g = int((g_idx + 0.5) * 256 / bins)
                    b = int((b_idx + 0.5) * 256 / bins)
                    
                    dominant_colors.append((r, g, b))
                    
            return dominant_colors
            
        except Exception as e:
            logger.warning(f"Failed to extract dominant colors: {e}")
            return []
            
    async def extract_session_metadata(self, session_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """提取会话级元数据"""
        if not session_data:
            return {}
            
        # 时间范围
        timestamps = [frame['timestamp'] for frame in session_data if 'timestamp' in frame]
        start_time = min(timestamps) if timestamps else None
        end_time = max(timestamps) if timestamps else None
        duration = (end_time - start_time).total_seconds() if start_time and end_time else 0
        
        # 模态统计
        all_modalities = set()
        for frame in session_data:
            all_modalities.update(frame.get('modalities', []))
            
        # 数据质量统计
        quality_metrics = await self._calculate_quality_metrics(session_data)
        
        return {
            'session_id': session_data[0].get('session_id', ''),
            'start_time': start_time,
            'end_time': end_time,
            'duration_seconds': duration,
            'total_frames': len(session_data),
            'modalities': list(all_modalities),
            'quality_metrics': quality_metrics
        }
        
    async def _calculate_quality_metrics(self, session_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """计算数据质量指标"""
        metrics = {
            'avg_blur_score': 0.0,
            'avg_brightness': 0.0,
            'avg_contrast': 0.0,
            'motion_frames_ratio': 0.0,
            'valid_depth_ratio': 0.0
        }
        
        try:
            blur_scores = []
            brightness_values = []
            contrast_values = []
            motion_frames = 0
            depth_ratios = []
            
            for frame in session_data:
                # RGB质量指标
                if 'rgb' in frame and isinstance(frame['rgb'], dict):
                    if 'blur_score' in frame['rgb']:
                        blur_scores.append(frame['rgb']['blur_score'])
                    if 'brightness' in frame['rgb']:
                        brightness_values.append(frame['rgb']['brightness'])
                    if 'contrast' in frame['rgb']:
                        contrast_values.append(frame['rgb']['contrast'])
                        
                # IMU运动检测
                if 'imu' in frame and isinstance(frame['imu'], dict):
                    if frame['imu'].get('motion_detected', False):
                        motion_frames += 1
                        
                # 深度图质量
                if 'depth' in frame and isinstance(frame['depth'], dict):
                    if 'valid_pixel_ratio' in frame['depth']:
                        depth_ratios.append(frame['depth']['valid_pixel_ratio'])
                        
            # 计算平均值
            if blur_scores:
                metrics['avg_blur_score'] = float(np.mean(blur_scores))
            if brightness_values:
                metrics['avg_brightness'] = float(np.mean(brightness_values))
            if contrast_values:
                metrics['avg_contrast'] = float(np.mean(contrast_values))
            if session_data:
                metrics['motion_frames_ratio'] = motion_frames / len(session_data)
            if depth_ratios:
                metrics['valid_depth_ratio'] = float(np.mean(depth_ratios))
                
        except Exception as e:
            logger.warning(f"Failed to calculate quality metrics: {e}")
            
        return metrics