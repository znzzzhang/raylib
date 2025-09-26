"""
数据压缩工具
"""

import asyncio
import logging
from typing import Dict, Any, Optional
import numpy as np
import cv2
import lz4.frame
import pickle
from PIL import Image
import io

logger = logging.getLogger(__name__)


class DataCompressor:
    """数据压缩器"""
    
    def __init__(self, compression_level: int = 6):
        self.compression_level = compression_level
        
    async def compress(self, data: Dict[str, Any]) -> bytes:
        """压缩数据"""
        try:
            # 预处理数据
            processed_data = await self._preprocess_data(data)
            
            # 序列化
            serialized_data = pickle.dumps(processed_data)
            
            # LZ4压缩
            compressed_data = lz4.frame.compress(
                serialized_data, 
                compression_level=self.compression_level
            )
            
            return compressed_data
            
        except Exception as e:
            logger.error(f"Compression failed: {e}")
            raise
            
    async def decompress(self, compressed_data: bytes) -> Dict[str, Any]:
        """解压缩数据"""
        try:
            # LZ4解压缩
            serialized_data = lz4.frame.decompress(compressed_data)
            
            # 反序列化
            data = pickle.loads(serialized_data)
            
            # 后处理数据
            processed_data = await self._postprocess_data(data)
            
            return processed_data
            
        except Exception as e:
            logger.error(f"Decompression failed: {e}")
            raise
            
    async def _preprocess_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """预处理数据以优化压缩"""
        processed = {}
        
        for key, value in data.items():
            if isinstance(value, np.ndarray):
                # 图像数据压缩
                if value.dtype == np.uint8 and len(value.shape) == 3:
                    processed[key] = await self._compress_image(value)
                else:
                    # 其他numpy数组
                    processed[key] = {
                        'type': 'numpy_array',
                        'data': value.tobytes(),
                        'shape': value.shape,
                        'dtype': str(value.dtype)
                    }
            elif isinstance(value, dict):
                # 递归处理字典
                processed[key] = await self._preprocess_data(value)
            else:
                processed[key] = value
                
        return processed
        
    async def _postprocess_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """后处理数据以恢复原始格式"""
        processed = {}
        
        for key, value in data.items():
            if isinstance(value, dict) and 'type' in value:
                if value['type'] == 'compressed_image':
                    processed[key] = await self._decompress_image(value)
                elif value['type'] == 'numpy_array':
                    processed[key] = np.frombuffer(
                        value['data'], 
                        dtype=value['dtype']
                    ).reshape(value['shape'])
                else:
                    processed[key] = value
            elif isinstance(value, dict):
                processed[key] = await self._postprocess_data(value)
            else:
                processed[key] = value
                
        return processed
        
    async def _compress_image(self, image: np.ndarray) -> Dict[str, Any]:
        """压缩图像数据"""
        try:
            # 转换为PIL图像
            pil_image = Image.fromarray(image)
            
            # 压缩为JPEG
            buffer = io.BytesIO()
            pil_image.save(buffer, format='JPEG', quality=85, optimize=True)
            compressed_data = buffer.getvalue()
            
            return {
                'type': 'compressed_image',
                'data': compressed_data,
                'shape': image.shape,
                'dtype': str(image.dtype)
            }
            
        except Exception as e:
            logger.warning(f"Image compression failed, using raw data: {e}")
            return {
                'type': 'numpy_array',
                'data': image.tobytes(),
                'shape': image.shape,
                'dtype': str(image.dtype)
            }
            
    async def _decompress_image(self, compressed_data: Dict[str, Any]) -> np.ndarray:
        """解压缩图像数据"""
        try:
            # 从JPEG数据恢复
            buffer = io.BytesIO(compressed_data['data'])
            pil_image = Image.open(buffer)
            image = np.array(pil_image)
            
            return image
            
        except Exception as e:
            logger.warning(f"Image decompression failed, using raw data: {e}")
            # 回退到原始数据
            return np.frombuffer(
                compressed_data['data'], 
                dtype=compressed_data['dtype']
            ).reshape(compressed_data['shape'])
            
    def get_compression_ratio(self, original_data: bytes, compressed_data: bytes) -> float:
        """计算压缩比"""
        if len(original_data) == 0:
            return 1.0
        return len(original_data) / len(compressed_data)
        
    def estimate_compressed_size(self, data: Dict[str, Any]) -> int:
        """估算压缩后的大小"""
        try:
            # 快速压缩以估算大小
            compressed = lz4.frame.compress(
                pickle.dumps(data), 
                compression_level=self.compression_level
            )
            return len(compressed)
        except:
            # 如果压缩失败，返回原始大小估算
            return len(pickle.dumps(data))