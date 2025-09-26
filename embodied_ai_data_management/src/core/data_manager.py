"""
数据管理器 - 统一的数据采集、存储、检索接口
"""

import asyncio
import logging
from typing import Dict, List, Optional, Any, Union
from datetime import datetime
from pathlib import Path
import numpy as np
from pydantic import BaseModel, Field

from .storage_manager import StorageManager
from .label_manager import LabelManager
from .retrieval_engine import RetrievalEngine
from ..utils.compression import DataCompressor
from ..utils.metadata import MetadataExtractor

logger = logging.getLogger(__name__)


class DataCollectionConfig(BaseModel):
    """数据采集配置"""
    session_id: str
    modalities: List[str] = Field(default=["rgb", "depth", "imu", "lidar"])
    resolution: Dict[str, tuple] = Field(default={"rgb": (1920, 1080), "depth": (640, 480)})
    fps: int = Field(default=30)
    compression_quality: int = Field(default=85)
    buffer_size: int = Field(default=1000)
    auto_labeling: bool = Field(default=True)


class DataManager:
    """统一数据管理器"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.storage_manager = StorageManager(config['storage'])
        self.label_manager = LabelManager(config['labeling'])
        self.retrieval_engine = RetrievalEngine(config['retrieval'])
        self.compressor = DataCompressor()
        self.metadata_extractor = MetadataExtractor()
        
        # 运行时状态
        self.active_sessions: Dict[str, DataCollectionConfig] = {}
        self.collection_tasks: Dict[str, asyncio.Task] = {}
        
    async def start_collection(self, config: DataCollectionConfig) -> str:
        """开始数据采集会话"""
        session_id = config.session_id
        
        if session_id in self.active_sessions:
            raise ValueError(f"Session {session_id} already exists")
            
        # 初始化存储
        await self.storage_manager.create_session(session_id)
        
        # 启动采集任务
        task = asyncio.create_task(self._collection_worker(config))
        self.collection_tasks[session_id] = task
        self.active_sessions[session_id] = config
        
        logger.info(f"Started data collection for session {session_id}")
        return session_id
        
    async def stop_collection(self, session_id: str) -> Dict[str, Any]:
        """停止数据采集会话"""
        if session_id not in self.active_sessions:
            raise ValueError(f"Session {session_id} not found")
            
        # 停止采集任务
        task = self.collection_tasks[session_id]
        task.cancel()
        
        try:
            await task
        except asyncio.CancelledError:
            pass
            
        # 清理资源
        del self.collection_tasks[session_id]
        del self.active_sessions[session_id]
        
        # 生成会话统计
        stats = await self.storage_manager.get_session_stats(session_id)
        
        logger.info(f"Stopped data collection for session {session_id}")
        return stats
        
    async def _collection_worker(self, config: DataCollectionConfig):
        """数据采集工作线程"""
        session_id = config.session_id
        frame_buffer = []
        
        try:
            while True:
                # 模拟数据采集 - 实际实现中这里会连接传感器
                frame_data = await self._collect_frame_data(config)
                
                if frame_data:
                    # 压缩数据
                    compressed_data = await self.compressor.compress(frame_data)
                    
                    # 提取元数据
                    metadata = await self.metadata_extractor.extract(frame_data)
                    
                    # 存储数据
                    frame_id = await self.storage_manager.store_frame(
                        session_id, compressed_data, metadata
                    )
                    
                    # 自动标签（如果启用）
                    if config.auto_labeling:
                        labels = await self._auto_label_frame(frame_data, metadata)
                        if labels:
                            await self.label_manager.add_labels(frame_id, labels)
                    
                    # 添加到缓冲区
                    frame_buffer.append({
                        'frame_id': frame_id,
                        'timestamp': metadata['timestamp'],
                        'modalities': list(frame_data.keys())
                    })
                    
                    # 定期清理缓冲区
                    if len(frame_buffer) >= config.buffer_size:
                        await self._flush_buffer(session_id, frame_buffer)
                        frame_buffer.clear()
                
                # 控制采集频率
                await asyncio.sleep(1.0 / config.fps)
                
        except asyncio.CancelledError:
            # 清理缓冲区
            if frame_buffer:
                await self._flush_buffer(session_id, frame_buffer)
            raise
            
    async def _collect_frame_data(self, config: DataCollectionConfig) -> Optional[Dict[str, Any]]:
        """采集单帧数据 - 实际实现中连接真实传感器"""
        # 这里应该连接实际的传感器数据源
        # 为了演示，我们生成模拟数据
        frame_data = {}
        
        for modality in config.modalities:
            if modality == "rgb":
                # 模拟RGB图像
                frame_data[modality] = np.random.randint(
                    0, 255, 
                    (*config.resolution[modality][::-1], 3), 
                    dtype=np.uint8
                )
            elif modality == "depth":
                # 模拟深度图
                frame_data[modality] = np.random.randint(
                    0, 1000, 
                    config.resolution[modality][::-1], 
                    dtype=np.uint16
                )
            elif modality == "imu":
                # 模拟IMU数据
                frame_data[modality] = {
                    'acceleration': np.random.randn(3),
                    'gyroscope': np.random.randn(3),
                    'magnetometer': np.random.randn(3)
                }
            elif modality == "lidar":
                # 模拟LiDAR点云
                frame_data[modality] = np.random.randn(1000, 3)
                
        return frame_data
        
    async def _auto_label_frame(self, frame_data: Dict[str, Any], metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """自动标签生成 - 实际实现中使用AI模型"""
        labels = []
        
        # 基于元数据的自动标签
        labels.append({
            'type': 'metadata',
            'category': 'timestamp',
            'value': metadata['timestamp'],
            'confidence': 1.0
        })
        
        # 基于图像内容的自动标签（简化版）
        if 'rgb' in frame_data:
            # 这里应该使用实际的计算机视觉模型
            # 例如检测物体、场景分类等
            labels.append({
                'type': 'content',
                'category': 'scene_type',
                'value': 'indoor',  # 简化示例
                'confidence': 0.8
            })
            
        return labels
        
    async def _flush_buffer(self, session_id: str, frame_buffer: List[Dict[str, Any]]):
        """刷新缓冲区到存储"""
        await self.storage_manager.batch_store_frames(session_id, frame_buffer)
        
    async def query_data(self, 
                        session_ids: Optional[List[str]] = None,
                        labels: Optional[Dict[str, Any]] = None,
                        time_range: Optional[tuple] = None,
                        modalities: Optional[List[str]] = None,
                        limit: int = 100) -> List[Dict[str, Any]]:
        """查询数据"""
        return await self.retrieval_engine.query(
            session_ids=session_ids,
            labels=labels,
            time_range=time_range,
            modalities=modalities,
            limit=limit
        )
        
    async def extract_training_data(self, 
                                  query_params: Dict[str, Any],
                                  output_format: str = "hdf5",
                                  output_path: Optional[str] = None) -> str:
        """提取训练数据"""
        # 查询数据
        frames = await self.query_data(**query_params)
        
        if not frames:
            raise ValueError("No data found matching query parameters")
            
        # 提取实际数据
        training_data = []
        for frame_info in frames:
            frame_data = await self.storage_manager.get_frame_data(
                frame_info['session_id'], 
                frame_info['frame_id']
            )
            training_data.append({
                'frame_id': frame_info['frame_id'],
                'data': frame_data,
                'labels': frame_info.get('labels', [])
            })
            
        # 保存为指定格式
        output_path = output_path or f"training_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{output_format}"
        
        if output_format == "hdf5":
            await self._save_as_hdf5(training_data, output_path)
        elif output_format == "zarr":
            await self._save_as_zarr(training_data, output_path)
        else:
            raise ValueError(f"Unsupported output format: {output_format}")
            
        return output_path
        
    async def _save_as_hdf5(self, training_data: List[Dict[str, Any]], output_path: str):
        """保存为HDF5格式"""
        import h5py
        
        with h5py.File(output_path, 'w') as f:
            for i, frame in enumerate(training_data):
                group = f.create_group(f"frame_{i}")
                group.attrs['frame_id'] = frame['frame_id']
                
                # 保存数据
                for modality, data in frame['data'].items():
                    if isinstance(data, np.ndarray):
                        group.create_dataset(modality, data=data, compression='gzip')
                    else:
                        group.attrs[f"{modality}_data"] = str(data)
                        
                # 保存标签
                if frame['labels']:
                    labels_group = group.create_group('labels')
                    for j, label in enumerate(frame['labels']):
                        label_group = labels_group.create_group(f"label_{j}")
                        for key, value in label.items():
                            if isinstance(value, (str, int, float)):
                                label_group.attrs[key] = value
                            else:
                                label_group.attrs[key] = str(value)
                                
    async def _save_as_zarr(self, training_data: List[Dict[str, Any]], output_path: str):
        """保存为Zarr格式"""
        import zarr
        
        root = zarr.open(output_path, mode='w')
        
        for i, frame in enumerate(training_data):
            group = root.create_group(f"frame_{i}")
            group.attrs['frame_id'] = frame['frame_id']
            
            # 保存数据
            for modality, data in frame['data'].items():
                if isinstance(data, np.ndarray):
                    group.create_dataset(modality, data=data, chunks=True, compression='blosc')
                else:
                    group.attrs[f"{modality}_data"] = str(data)
                    
            # 保存标签
            if frame['labels']:
                labels_group = group.create_group('labels')
                for j, label in enumerate(frame['labels']):
                    label_group = labels_group.create_group(f"label_{j}")
                    for key, value in label.items():
                        if isinstance(value, (str, int, float)):
                            label_group.attrs[key] = value
                        else:
                            label_group.attrs[key] = str(value)