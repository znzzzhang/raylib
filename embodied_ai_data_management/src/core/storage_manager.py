"""
存储管理器 - 分层存储方案，优化存储成本和访问性能
"""

import asyncio
import logging
import hashlib
import json
from typing import Dict, List, Optional, Any, Union
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import redis
import clickhouse_connect
from minio import Minio
from minio.error import S3Error
import zarr
import h5py

logger = logging.getLogger(__name__)


class StorageConfig:
    """存储配置"""
    def __init__(self, config: Dict[str, Any]):
        # Redis配置（热数据缓存）
        self.redis_host = config.get('redis', {}).get('host', 'localhost')
        self.redis_port = config.get('redis', {}).get('port', 6379)
        self.redis_db = config.get('redis', {}).get('db', 0)
        self.redis_ttl = config.get('redis', {}).get('ttl', 3600)  # 1小时
        
        # ClickHouse配置（元数据和索引）
        self.clickhouse_host = config.get('clickhouse', {}).get('host', 'localhost')
        self.clickhouse_port = config.get('clickhouse', {}).get('port', 8123)
        self.clickhouse_database = config.get('clickhouse', {}).get('database', 'embodied_ai')
        
        # MinIO配置（冷数据存储）
        self.minio_endpoint = config.get('minio', {}).get('endpoint', 'localhost:9000')
        self.minio_access_key = config.get('minio', {}).get('access_key', 'minioadmin')
        self.minio_secret_key = config.get('minio', {}).get('secret_key', 'minioadmin')
        self.minio_bucket = config.get('minio', {}).get('bucket', 'embodied-ai-data')
        
        # 存储策略
        self.hot_data_ttl = config.get('hot_data_ttl', 7 * 24 * 3600)  # 7天
        self.compression_level = config.get('compression_level', 6)
        self.chunk_size = config.get('chunk_size', 1024 * 1024)  # 1MB


class StorageManager:
    """分层存储管理器"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = StorageConfig(config)
        self._init_connections()
        
    def _init_connections(self):
        """初始化存储连接"""
        # Redis连接（热数据）
        self.redis_client = redis.Redis(
            host=self.config.redis_host,
            port=self.config.redis_port,
            db=self.config.redis_db,
            decode_responses=True
        )
        
        # ClickHouse连接（元数据）
        self.clickhouse_client = clickhouse_connect.get_client(
            host=self.config.clickhouse_host,
            port=self.config.clickhouse_port,
            database=self.config.clickhouse_database
        )
        
        # MinIO连接（冷数据）
        self.minio_client = Minio(
            self.config.minio_endpoint,
            access_key=self.config.minio_access_key,
            secret_key=self.config.minio_secret_key,
            secure=False
        )
        
        # 确保MinIO存储桶存在
        self._ensure_bucket_exists()
        
        # 初始化ClickHouse表
        self._init_clickhouse_tables()
        
    def _ensure_bucket_exists(self):
        """确保MinIO存储桶存在"""
        try:
            if not self.minio_client.bucket_exists(self.config.minio_bucket):
                self.minio_client.make_bucket(self.config.minio_bucket)
                logger.info(f"Created MinIO bucket: {self.config.minio_bucket}")
        except S3Error as e:
            logger.error(f"Failed to create MinIO bucket: {e}")
            raise
            
    def _init_clickhouse_tables(self):
        """初始化ClickHouse表结构"""
        # 会话表
        self.clickhouse_client.command("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id String,
                start_time DateTime,
                end_time Nullable(DateTime),
                modalities Array(String),
                total_frames UInt64,
                total_size UInt64,
                status String,
                created_at DateTime DEFAULT now()
            ) ENGINE = MergeTree()
            ORDER BY (session_id, start_time)
        """)
        
        # 帧元数据表
        self.clickhouse_client.command("""
            CREATE TABLE IF NOT EXISTS frame_metadata (
                session_id String,
                frame_id String,
                frame_index UInt64,
                timestamp DateTime,
                modalities Array(String),
                data_size UInt64,
                compression_ratio Float32,
                storage_path String,
                storage_type String,
                created_at DateTime DEFAULT now()
            ) ENGINE = MergeTree()
            ORDER BY (session_id, frame_index)
        """)
        
        # 标签表
        self.clickhouse_client.command("""
            CREATE TABLE IF NOT EXISTS frame_labels (
                session_id String,
                frame_id String,
                label_type String,
                label_category String,
                label_value String,
                confidence Float32,
                created_at DateTime DEFAULT now()
            ) ENGINE = MergeTree()
            ORDER BY (session_id, frame_id, label_type)
        """)
        
    async def create_session(self, session_id: str) -> bool:
        """创建新的数据采集会话"""
        try:
            # 在ClickHouse中创建会话记录
            self.clickhouse_client.insert(
                'sessions',
                [{
                    'session_id': session_id,
                    'start_time': datetime.now(),
                    'end_time': None,
                    'modalities': [],
                    'total_frames': 0,
                    'total_size': 0,
                    'status': 'active'
                }]
            )
            
            logger.info(f"Created session: {session_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create session {session_id}: {e}")
            return False
            
    async def store_frame(self, 
                         session_id: str, 
                         frame_data: Dict[str, Any], 
                         metadata: Dict[str, Any]) -> str:
        """存储单帧数据"""
        frame_id = self._generate_frame_id(session_id, metadata['timestamp'])
        
        # 计算数据大小和压缩比
        original_size = sum(
            data.nbytes if isinstance(data, np.ndarray) else len(str(data).encode())
            for data in frame_data.values()
        )
        
        # 压缩数据
        compressed_data = await self._compress_frame_data(frame_data)
        compressed_size = len(compressed_data)
        compression_ratio = original_size / compressed_size if compressed_size > 0 else 1.0
        
        # 存储到热数据（Redis）
        await self._store_to_hot_storage(frame_id, compressed_data, metadata)
        
        # 存储到冷数据（MinIO）
        storage_path = await self._store_to_cold_storage(session_id, frame_id, compressed_data)
        
        # 更新元数据到ClickHouse
        await self._update_frame_metadata(
            session_id, frame_id, metadata, 
            compressed_size, compression_ratio, storage_path
        )
        
        return frame_id
        
    async def get_frame_data(self, session_id: str, frame_id: str) -> Optional[Dict[str, Any]]:
        """获取帧数据"""
        # 首先尝试从热存储获取
        frame_data = await self._get_from_hot_storage(frame_id)
        
        if frame_data is None:
            # 从冷存储获取
            frame_data = await self._get_from_cold_storage(session_id, frame_id)
            
            if frame_data:
                # 重新缓存到热存储
                await self._store_to_hot_storage(frame_id, frame_data, {})
        
        if frame_data:
            # 解压缩数据
            return await self._decompress_frame_data(frame_data)
            
        return None
        
    async def batch_store_frames(self, session_id: str, frame_buffer: List[Dict[str, Any]]):
        """批量存储帧数据"""
        if not frame_buffer:
            return
            
        # 批量存储到冷存储
        storage_paths = await self._batch_store_to_cold_storage(session_id, frame_buffer)
        
        # 批量更新元数据
        await self._batch_update_metadata(session_id, frame_buffer, storage_paths)
        
    async def _compress_frame_data(self, frame_data: Dict[str, Any]) -> bytes:
        """压缩帧数据"""
        import pickle
        import lz4.frame
        
        # 序列化数据
        serialized_data = pickle.dumps(frame_data)
        
        # LZ4压缩
        compressed_data = lz4.frame.compress(serialized_data, compression_level=self.config.compression_level)
        
        return compressed_data
        
    async def _decompress_frame_data(self, compressed_data: bytes) -> Dict[str, Any]:
        """解压缩帧数据"""
        import pickle
        import lz4.frame
        
        # LZ4解压缩
        serialized_data = lz4.frame.decompress(compressed_data)
        
        # 反序列化数据
        frame_data = pickle.loads(serialized_data)
        
        return frame_data
        
    async def _store_to_hot_storage(self, frame_id: str, data: bytes, metadata: Dict[str, Any]):
        """存储到热存储（Redis）"""
        try:
            # 存储数据
            self.redis_client.setex(
                f"frame_data:{frame_id}",
                self.config.redis_ttl,
                data
            )
            
            # 存储元数据
            if metadata:
                self.redis_client.setex(
                    f"frame_metadata:{frame_id}",
                    self.config.redis_ttl,
                    json.dumps(metadata)
                )
                
        except Exception as e:
            logger.warning(f"Failed to store to hot storage: {e}")
            
    async def _get_from_hot_storage(self, frame_id: str) -> Optional[bytes]:
        """从热存储获取数据"""
        try:
            data = self.redis_client.get(f"frame_data:{frame_id}")
            return data.encode('latin-1') if data else None
        except Exception as e:
            logger.warning(f"Failed to get from hot storage: {e}")
            return None
            
    async def _store_to_cold_storage(self, session_id: str, frame_id: str, data: bytes) -> str:
        """存储到冷存储（MinIO）"""
        storage_path = f"sessions/{session_id}/frames/{frame_id}.lz4"
        
        try:
            # 上传到MinIO
            self.minio_client.put_object(
                self.config.minio_bucket,
                storage_path,
                data,
                length=len(data)
            )
            
            return storage_path
            
        except S3Error as e:
            logger.error(f"Failed to store to cold storage: {e}")
            raise
            
    async def _get_from_cold_storage(self, session_id: str, frame_id: str) -> Optional[bytes]:
        """从冷存储获取数据"""
        storage_path = f"sessions/{session_id}/frames/{frame_id}.lz4"
        
        try:
            response = self.minio_client.get_object(self.config.minio_bucket, storage_path)
            data = response.read()
            response.close()
            response.release_conn()
            
            return data
            
        except S3Error as e:
            if e.code == 'NoSuchKey':
                logger.warning(f"Frame not found in cold storage: {frame_id}")
                return None
            else:
                logger.error(f"Failed to get from cold storage: {e}")
                raise
                
    async def _batch_store_to_cold_storage(self, session_id: str, frame_buffer: List[Dict[str, Any]]) -> List[str]:
        """批量存储到冷存储"""
        storage_paths = []
        
        for frame_info in frame_buffer:
            frame_id = frame_info['frame_id']
            # 这里需要获取实际的压缩数据
            # 简化实现，实际应该从frame_info中获取
            data = b"dummy_data"  # 实际实现中应该是压缩后的数据
            storage_path = await self._store_to_cold_storage(session_id, frame_id, data)
            storage_paths.append(storage_path)
            
        return storage_paths
        
    async def _update_frame_metadata(self, 
                                   session_id: str, 
                                   frame_id: str, 
                                   metadata: Dict[str, Any],
                                   data_size: int,
                                   compression_ratio: float,
                                   storage_path: str):
        """更新帧元数据"""
        try:
            self.clickhouse_client.insert(
                'frame_metadata',
                [{
                    'session_id': session_id,
                    'frame_id': frame_id,
                    'frame_index': metadata.get('frame_index', 0),
                    'timestamp': metadata['timestamp'],
                    'modalities': list(metadata.get('modalities', [])),
                    'data_size': data_size,
                    'compression_ratio': compression_ratio,
                    'storage_path': storage_path,
                    'storage_type': 'lz4'
                }]
            )
        except Exception as e:
            logger.error(f"Failed to update frame metadata: {e}")
            
    async def _batch_update_metadata(self, 
                                   session_id: str, 
                                   frame_buffer: List[Dict[str, Any]], 
                                   storage_paths: List[str]):
        """批量更新元数据"""
        metadata_records = []
        
        for i, frame_info in enumerate(frame_buffer):
            metadata_records.append({
                'session_id': session_id,
                'frame_id': frame_info['frame_id'],
                'frame_index': i,
                'timestamp': frame_info['timestamp'],
                'modalities': frame_info['modalities'],
                'data_size': 0,  # 实际实现中应该计算真实大小
                'compression_ratio': 1.0,
                'storage_path': storage_paths[i] if i < len(storage_paths) else '',
                'storage_type': 'lz4'
            })
            
        try:
            self.clickhouse_client.insert('frame_metadata', metadata_records)
        except Exception as e:
            logger.error(f"Failed to batch update metadata: {e}")
            
    def _generate_frame_id(self, session_id: str, timestamp: datetime) -> str:
        """生成帧ID"""
        timestamp_str = timestamp.strftime('%Y%m%d_%H%M%S_%f')
        return f"{session_id}_{timestamp_str}"
        
    async def get_session_stats(self, session_id: str) -> Dict[str, Any]:
        """获取会话统计信息"""
        try:
            # 从ClickHouse查询统计信息
            result = self.clickhouse_client.query(f"""
                SELECT 
                    total_frames,
                    total_size,
                    avg(compression_ratio) as avg_compression_ratio,
                    min(timestamp) as start_time,
                    max(timestamp) as end_time
                FROM frame_metadata 
                WHERE session_id = '{session_id}'
            """)
            
            if result.result_rows:
                row = result.result_rows[0]
                return {
                    'total_frames': row[0],
                    'total_size': row[1],
                    'avg_compression_ratio': row[2],
                    'start_time': row[3],
                    'end_time': row[4]
                }
            else:
                return {
                    'total_frames': 0,
                    'total_size': 0,
                    'avg_compression_ratio': 1.0,
                    'start_time': None,
                    'end_time': None
                }
                
        except Exception as e:
            logger.error(f"Failed to get session stats: {e}")
            return {}
            
    async def cleanup_old_data(self, days: int = 30):
        """清理旧数据"""
        cutoff_date = datetime.now() - timedelta(days=days)
        
        try:
            # 清理ClickHouse中的旧元数据
            self.clickhouse_client.command(f"""
                DELETE FROM frame_metadata 
                WHERE timestamp < '{cutoff_date.strftime('%Y-%m-%d %H:%M:%S')}'
            """)
            
            # 清理MinIO中的旧数据
            # 这里需要实现MinIO对象的清理逻辑
            
            logger.info(f"Cleaned up data older than {days} days")
            
        except Exception as e:
            logger.error(f"Failed to cleanup old data: {e}")