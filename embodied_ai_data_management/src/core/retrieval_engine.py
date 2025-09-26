"""
检索引擎 - 高效的数据检索和查询系统
"""

import asyncio
import logging
from typing import Dict, List, Optional, Any, Union, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
import numpy as np
from elasticsearch import AsyncElasticsearch
import clickhouse_connect
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


@dataclass
class QueryResult:
    """查询结果"""
    frame_id: str
    session_id: str
    timestamp: datetime
    modalities: List[str]
    labels: List[Dict[str, Any]]
    score: float
    metadata: Dict[str, Any]


class SpatialQuery(BaseModel):
    """空间查询条件"""
    bounding_box: Optional[Tuple[float, float, float, float]] = None  # x, y, width, height
    center_point: Optional[Tuple[float, float]] = None
    radius: Optional[float] = None
    polygon: Optional[List[Tuple[float, float]]] = None


class TemporalQuery(BaseModel):
    """时间查询条件"""
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    duration_min: Optional[float] = None  # 最小持续时间（秒）
    duration_max: Optional[float] = None  # 最大持续时间（秒）
    time_patterns: Optional[List[str]] = None  # 时间模式，如["morning", "weekday"]


class ModalityQuery(BaseModel):
    """模态查询条件"""
    required_modalities: Optional[List[str]] = None
    excluded_modalities: Optional[List[str]] = None
    quality_threshold: Optional[float] = None


class LabelQuery(BaseModel):
    """标签查询条件"""
    label_types: Optional[List[str]] = None
    categories: Optional[List[str]] = None
    values: Optional[List[str]] = None
    confidence_threshold: Optional[float] = None
    exact_match: bool = False


class RetrievalQuery(BaseModel):
    """检索查询模型"""
    session_ids: Optional[List[str]] = None
    spatial_query: Optional[SpatialQuery] = None
    temporal_query: Optional[TemporalQuery] = None
    modality_query: Optional[ModalityQuery] = None
    label_query: Optional[LabelQuery] = None
    limit: int = Field(default=100, ge=1, le=10000)
    offset: int = Field(default=0, ge=0)
    sort_by: Optional[str] = None  # timestamp, confidence, score
    sort_order: str = Field(default="desc", regex="^(asc|desc)$")


class RetrievalEngine:
    """检索引擎"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # Elasticsearch连接
        self.es_client = AsyncElasticsearch(
            hosts=[config['elasticsearch']['host']],
            http_auth=config['elasticsearch'].get('auth')
        )
        
        # ClickHouse连接
        self.clickhouse_client = clickhouse_connect.get_client(
            host=config['clickhouse']['host'],
            port=config['clickhouse']['port'],
            database=config['clickhouse']['database']
        )
        
        # 缓存配置
        self.cache_ttl = config.get('cache_ttl', 300)  # 5分钟
        self.query_cache = {}
        
    async def query(self, 
                   session_ids: Optional[List[str]] = None,
                   labels: Optional[Dict[str, Any]] = None,
                   time_range: Optional[Tuple[datetime, datetime]] = None,
                   modalities: Optional[List[str]] = None,
                   limit: int = 100) -> List[Dict[str, Any]]:
        """简化的查询接口"""
        # 构建查询对象
        query = RetrievalQuery(
            session_ids=session_ids,
            modalities=modalities,
            limit=limit
        )
        
        if time_range:
            query.temporal_query = TemporalQuery(
                start_time=time_range[0],
                end_time=time_range[1]
            )
            
        if labels:
            query.label_query = LabelQuery(
                categories=labels.get('categories'),
                values=labels.get('values'),
                confidence_threshold=labels.get('confidence_threshold', 0.0)
            )
            
        # 执行查询
        results = await self.advanced_query(query)
        
        # 转换为简单格式
        return [
            {
                'frame_id': result.frame_id,
                'session_id': result.session_id,
                'timestamp': result.timestamp.isoformat(),
                'modalities': result.modalities,
                'labels': result.labels,
                'score': result.score
            }
            for result in results
        ]
        
    async def advanced_query(self, query: RetrievalQuery) -> List[QueryResult]:
        """高级查询接口"""
        try:
            # 检查缓存
            cache_key = self._generate_cache_key(query)
            if cache_key in self.query_cache:
                cached_result, timestamp = self.query_cache[cache_key]
                if datetime.now() - timestamp < timedelta(seconds=self.cache_ttl):
                    return cached_result
                    
            # 构建Elasticsearch查询
            es_query = await self._build_elasticsearch_query(query)
            
            # 执行Elasticsearch查询
            es_response = await self.es_client.search(
                index="frame_labels",
                body=es_query
            )
            
            # 解析结果
            frame_ids = []
            frame_scores = {}
            
            for hit in es_response['hits']['hits']:
                frame_id = hit['_source']['frame_id']
                frame_ids.append(frame_id)
                frame_scores[frame_id] = hit['_score']
                
            if not frame_ids:
                return []
                
            # 从ClickHouse获取详细元数据
            metadata_results = await self._get_frame_metadata(frame_ids)
            
            # 合并结果
            results = []
            for frame_id in frame_ids:
                if frame_id in metadata_results:
                    metadata = metadata_results[frame_id]
                    
                    # 获取标签信息
                    labels = await self._get_frame_labels(frame_id)
                    
                    result = QueryResult(
                        frame_id=frame_id,
                        session_id=metadata['session_id'],
                        timestamp=metadata['timestamp'],
                        modalities=metadata['modalities'],
                        labels=labels,
                        score=frame_scores.get(frame_id, 0.0),
                        metadata=metadata
                    )
                    results.append(result)
                    
            # 排序
            if query.sort_by:
                results = self._sort_results(results, query.sort_by, query.sort_order)
                
            # 分页
            start_idx = query.offset
            end_idx = start_idx + query.limit
            results = results[start_idx:end_idx]
            
            # 缓存结果
            self.query_cache[cache_key] = (results, datetime.now())
            
            return results
            
        except Exception as e:
            logger.error(f"Query failed: {e}")
            return []
            
    async def _build_elasticsearch_query(self, query: RetrievalQuery) -> Dict[str, Any]:
        """构建Elasticsearch查询"""
        es_query = {
            "query": {"bool": {"must": []}},
            "size": query.limit + query.offset,
            "sort": []
        }
        
        # 会话ID过滤
        if query.session_ids:
            es_query["query"]["bool"]["must"].append({
                "terms": {"session_id": query.session_ids}
            })
            
        # 标签查询
        if query.label_query:
            label_conditions = []
            
            if query.label_query.categories:
                label_conditions.append({
                    "terms": {"category": query.label_query.categories}
                })
                
            if query.label_query.values:
                if query.label_query.exact_match:
                    label_conditions.append({
                        "terms": {"value": query.label_query.values}
                    })
                else:
                    label_conditions.append({
                        "terms": {"value.keyword": query.label_query.values}
                    })
                    
            if query.label_query.confidence_threshold is not None:
                label_conditions.append({
                    "range": {"confidence": {"gte": query.label_query.confidence_threshold}}
                })
                
            if label_conditions:
                es_query["query"]["bool"]["must"].extend(label_conditions)
                
        # 时间查询
        if query.temporal_query:
            time_conditions = []
            
            if query.temporal_query.start_time:
                time_conditions.append({
                    "range": {"created_at": {"gte": query.temporal_query.start_time.isoformat()}}
                })
                
            if query.temporal_query.end_time:
                time_conditions.append({
                    "range": {"created_at": {"lte": query.temporal_query.end_time.isoformat()}}
                })
                
            if time_conditions:
                es_query["query"]["bool"]["must"].extend(time_conditions)
                
        # 空间查询
        if query.spatial_query:
            spatial_conditions = []
            
            if query.spatial_query.bounding_box:
                bbox = query.spatial_query.bounding_box
                spatial_conditions.append({
                    "nested": {
                        "path": "spatial_info.bounding_box",
                        "query": {
                            "bool": {
                                "must": [
                                    {"range": {"spatial_info.bounding_box.x": {"gte": bbox[0]}}},
                                    {"range": {"spatial_info.bounding_box.y": {"gte": bbox[1]}}},
                                    {"range": {"spatial_info.bounding_box.x": {"lte": bbox[0] + bbox[2]}}},
                                    {"range": {"spatial_info.bounding_box.y": {"lte": bbox[1] + bbox[3]}}}
                                ]
                            }
                        }
                    }
                })
                
            if query.spatial_query.center_point and query.spatial_query.radius:
                center = query.spatial_query.center_point
                radius = query.spatial_query.radius
                spatial_conditions.append({
                    "nested": {
                        "path": "spatial_info.bounding_box",
                        "query": {
                            "bool": {
                                "must": [
                                    {"range": {"spatial_info.bounding_box.x": {"gte": center[0] - radius}}},
                                    {"range": {"spatial_info.bounding_box.x": {"lte": center[0] + radius}}},
                                    {"range": {"spatial_info.bounding_box.y": {"gte": center[1] - radius}}},
                                    {"range": {"spatial_info.bounding_box.y": {"lte": center[1] + radius}}}
                                ]
                            }
                        }
                    }
                })
                
            if spatial_conditions:
                es_query["query"]["bool"]["must"].extend(spatial_conditions)
                
        # 排序
        if query.sort_by:
            sort_field = self._get_sort_field(query.sort_by)
            es_query["sort"].append({sort_field: {"order": query.sort_order}})
        else:
            es_query["sort"].append({"created_at": {"order": "desc"}})
            
        return es_query
        
    async def _get_frame_metadata(self, frame_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """从ClickHouse获取帧元数据"""
        try:
            if not frame_ids:
                return {}
                
            # 构建IN查询
            frame_ids_str = "', '".join(frame_ids)
            
            result = self.clickhouse_client.query(f"""
                SELECT 
                    frame_id,
                    session_id,
                    timestamp,
                    modalities,
                    data_size,
                    compression_ratio,
                    storage_path,
                    storage_type
                FROM frame_metadata 
                WHERE frame_id IN ('{frame_ids_str}')
            """)
            
            metadata = {}
            for row in result.result_rows:
                metadata[row[0]] = {
                    'session_id': row[1],
                    'timestamp': row[2],
                    'modalities': row[3],
                    'data_size': row[4],
                    'compression_ratio': row[5],
                    'storage_path': row[6],
                    'storage_type': row[7]
                }
                
            return metadata
            
        except Exception as e:
            logger.error(f"Failed to get frame metadata: {e}")
            return {}
            
    async def _get_frame_labels(self, frame_id: str) -> List[Dict[str, Any]]:
        """获取帧标签"""
        try:
            response = await self.es_client.search(
                index="frame_labels",
                body={
                    "query": {"term": {"frame_id": frame_id}},
                    "size": 1000
                }
            )
            
            labels = []
            for hit in response['hits']['hits']:
                source = hit['_source']
                labels.append({
                    'type': source['label_type'],
                    'category': source['category'],
                    'value': source['value'],
                    'confidence': source['confidence'],
                    'spatial_info': source.get('spatial_info'),
                    'temporal_info': source.get('temporal_info')
                })
                
            return labels
            
        except Exception as e:
            logger.error(f"Failed to get frame labels: {e}")
            return []
            
    def _sort_results(self, 
                     results: List[QueryResult], 
                     sort_by: str, 
                     sort_order: str) -> List[QueryResult]:
        """排序结果"""
        reverse = sort_order == "desc"
        
        if sort_by == "timestamp":
            return sorted(results, key=lambda x: x.timestamp, reverse=reverse)
        elif sort_by == "confidence":
            return sorted(results, key=lambda x: max([l.get('confidence', 0) for l in x.labels], default=0), reverse=reverse)
        elif sort_by == "score":
            return sorted(results, key=lambda x: x.score, reverse=reverse)
        else:
            return results
            
    def _get_sort_field(self, sort_by: str) -> str:
        """获取排序字段"""
        field_mapping = {
            "timestamp": "created_at",
            "confidence": "confidence",
            "score": "_score"
        }
        return field_mapping.get(sort_by, "created_at")
        
    def _generate_cache_key(self, query: RetrievalQuery) -> str:
        """生成缓存键"""
        import hashlib
        import json
        
        # 将查询对象转换为可哈希的字典
        query_dict = query.dict()
        query_str = json.dumps(query_dict, sort_keys=True, default=str)
        return hashlib.md5(query_str.encode()).hexdigest()
        
    async def search_by_similarity(self, 
                                  query_vector: np.ndarray,
                                  modality: str = "rgb",
                                  limit: int = 100) -> List[QueryResult]:
        """基于相似度的搜索（需要向量数据库支持）"""
        # 这里需要集成向量数据库，如Pinecone、Weaviate等
        # 简化实现，返回空结果
        logger.warning("Similarity search not implemented yet")
        return []
        
    async def search_by_text(self, 
                           text_query: str,
                           modality: str = "all",
                           limit: int = 100) -> List[QueryResult]:
        """基于文本的搜索"""
        try:
            # 构建文本搜索查询
            es_query = {
                "query": {
                    "multi_match": {
                        "query": text_query,
                        "fields": ["value", "category", "spatial_info.*", "temporal_info.*"]
                    }
                },
                "size": limit,
                "sort": [{"_score": {"order": "desc"}}]
            }
            
            response = await self.es_client.search(
                index="frame_labels",
                body=es_query
            )
            
            # 解析结果
            frame_ids = [hit['_source']['frame_id'] for hit in response['hits']['hits']]
            metadata_results = await self._get_frame_metadata(frame_ids)
            
            results = []
            for hit in response['hits']['hits']:
                frame_id = hit['_source']['frame_id']
                if frame_id in metadata_results:
                    metadata = metadata_results[frame_id]
                    labels = await self._get_frame_labels(frame_id)
                    
                    result = QueryResult(
                        frame_id=frame_id,
                        session_id=metadata['session_id'],
                        timestamp=metadata['timestamp'],
                        modalities=metadata['modalities'],
                        labels=labels,
                        score=hit['_score'],
                        metadata=metadata
                    )
                    results.append(result)
                    
            return results
            
        except Exception as e:
            logger.error(f"Text search failed: {e}")
            return []
            
    async def get_statistics(self, 
                           session_ids: Optional[List[str]] = None,
                           time_range: Optional[Tuple[datetime, datetime]] = None) -> Dict[str, Any]:
        """获取统计信息"""
        try:
            # 构建查询条件
            conditions = []
            if session_ids:
                session_ids_str = "', '".join(session_ids)
                conditions.append(f"session_id IN ('{session_ids_str}')")
                
            if time_range:
                start_time = time_range[0].strftime('%Y-%m-%d %H:%M:%S')
                end_time = time_range[1].strftime('%Y-%m-%d %H:%M:%S')
                conditions.append(f"timestamp BETWEEN '{start_time}' AND '{end_time}'")
                
            where_clause = " AND ".join(conditions) if conditions else "1=1"
            
            # 查询统计信息
            result = self.clickhouse_client.query(f"""
                SELECT 
                    COUNT(*) as total_frames,
                    COUNT(DISTINCT session_id) as total_sessions,
                    SUM(data_size) as total_size,
                    AVG(compression_ratio) as avg_compression_ratio,
                    MIN(timestamp) as earliest_timestamp,
                    MAX(timestamp) as latest_timestamp
                FROM frame_metadata 
                WHERE {where_clause}
            """)
            
            if result.result_rows:
                row = result.result_rows[0]
                return {
                    'total_frames': row[0],
                    'total_sessions': row[1],
                    'total_size': row[2],
                    'avg_compression_ratio': row[3],
                    'earliest_timestamp': row[4],
                    'latest_timestamp': row[5]
                }
            else:
                return {
                    'total_frames': 0,
                    'total_sessions': 0,
                    'total_size': 0,
                    'avg_compression_ratio': 0,
                    'earliest_timestamp': None,
                    'latest_timestamp': None
                }
                
        except Exception as e:
            logger.error(f"Failed to get statistics: {e}")
            return {}
            
    async def clear_cache(self):
        """清理查询缓存"""
        self.query_cache.clear()
        logger.info("Query cache cleared")