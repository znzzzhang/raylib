"""
标签管理器 - 细粒度标签系统，支持帧级、对象级、行为级标注
"""

import asyncio
import logging
import json
from typing import Dict, List, Optional, Any, Union, Tuple
from datetime import datetime
from enum import Enum
import numpy as np
from pydantic import BaseModel, Field
import clickhouse_connect
from elasticsearch import AsyncElasticsearch

logger = logging.getLogger(__name__)


class LabelType(str, Enum):
    """标签类型枚举"""
    FRAME_LEVEL = "frame_level"      # 帧级标签
    OBJECT_LEVEL = "object_level"    # 对象级标签
    BEHAVIOR_LEVEL = "behavior_level"  # 行为级标签
    SCENE_LEVEL = "scene_level"      # 场景级标签
    TEMPORAL_LEVEL = "temporal_level"  # 时间级标签


class LabelCategory(str, Enum):
    """标签类别枚举"""
    # 对象类别
    PERSON = "person"
    VEHICLE = "vehicle"
    FURNITURE = "furniture"
    TOOL = "tool"
    FOOD = "food"
    
    # 行为类别
    WALKING = "walking"
    SITTING = "sitting"
    GRASPING = "grasping"
    LOOKING = "looking"
    TALKING = "talking"
    
    # 场景类别
    INDOOR = "indoor"
    OUTDOOR = "outdoor"
    KITCHEN = "kitchen"
    LIVING_ROOM = "living_room"
    BEDROOM = "bedroom"
    
    # 时间类别
    MORNING = "morning"
    AFTERNOON = "afternoon"
    EVENING = "evening"
    NIGHT = "night"


class LabelValue(BaseModel):
    """标签值模型"""
    value: Union[str, int, float, List[float], Dict[str, Any]]
    confidence: float = Field(ge=0.0, le=1.0)
    metadata: Optional[Dict[str, Any]] = None


class BoundingBox(BaseModel):
    """边界框模型"""
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    width: float = Field(ge=0.0, le=1.0)
    height: float = Field(ge=0.0, le=1.0)


class ObjectLabel(BaseModel):
    """对象级标签"""
    object_id: str
    category: LabelCategory
    bounding_box: BoundingBox
    attributes: Dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(ge=0.0, le=1.0)


class BehaviorLabel(BaseModel):
    """行为级标签"""
    behavior_id: str
    category: LabelCategory
    start_frame: int
    end_frame: int
    participants: List[str] = Field(default_factory=list)  # 参与的对象ID
    confidence: float = Field(ge=0.0, le=1.0)
    attributes: Dict[str, Any] = Field(default_factory=dict)


class FrameLabel(BaseModel):
    """帧级标签"""
    frame_id: str
    session_id: str
    label_type: LabelType
    category: LabelCategory
    value: LabelValue
    spatial_info: Optional[Dict[str, Any]] = None  # 空间信息（如边界框）
    temporal_info: Optional[Dict[str, Any]] = None  # 时间信息
    created_at: datetime = Field(default_factory=datetime.now)
    created_by: str = "system"  # 标注者


class LabelManager:
    """标签管理器"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.clickhouse_client = clickhouse_connect.get_client(
            host=config['clickhouse']['host'],
            port=config['clickhouse']['port'],
            database=config['clickhouse']['database']
        )
        
        # Elasticsearch用于标签检索
        self.es_client = AsyncElasticsearch(
            hosts=[config['elasticsearch']['host']],
            http_auth=config['elasticsearch'].get('auth')
        )
        
        # 初始化Elasticsearch索引
        asyncio.create_task(self._init_elasticsearch_indices())
        
    async def _init_elasticsearch_indices(self):
        """初始化Elasticsearch索引"""
        try:
            # 创建标签索引
            index_mapping = {
                "mappings": {
                    "properties": {
                        "frame_id": {"type": "keyword"},
                        "session_id": {"type": "keyword"},
                        "label_type": {"type": "keyword"},
                        "category": {"type": "keyword"},
                        "value": {"type": "text"},
                        "confidence": {"type": "float"},
                        "spatial_info": {"type": "object"},
                        "temporal_info": {"type": "object"},
                        "created_at": {"type": "date"},
                        "created_by": {"type": "keyword"}
                    }
                }
            }
            
            if not await self.es_client.indices.exists(index="frame_labels"):
                await self.es_client.indices.create(
                    index="frame_labels",
                    body=index_mapping
                )
                logger.info("Created Elasticsearch index: frame_labels")
                
        except Exception as e:
            logger.error(f"Failed to initialize Elasticsearch indices: {e}")
            
    async def add_labels(self, frame_id: str, labels: List[Dict[str, Any]]) -> bool:
        """添加标签到帧"""
        try:
            # 解析标签
            frame_labels = []
            for label_data in labels:
                frame_label = FrameLabel(
                    frame_id=frame_id,
                    session_id=label_data.get('session_id', ''),
                    label_type=LabelType(label_data['type']),
                    category=LabelCategory(label_data['category']),
                    value=LabelValue(
                        value=label_data['value'],
                        confidence=label_data.get('confidence', 1.0),
                        metadata=label_data.get('metadata')
                    ),
                    spatial_info=label_data.get('spatial_info'),
                    temporal_info=label_data.get('temporal_info'),
                    created_by=label_data.get('created_by', 'system')
                )
                frame_labels.append(frame_label)
                
            # 存储到ClickHouse
            await self._store_labels_to_clickhouse(frame_labels)
            
            # 存储到Elasticsearch
            await self._store_labels_to_elasticsearch(frame_labels)
            
            logger.info(f"Added {len(frame_labels)} labels to frame {frame_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to add labels: {e}")
            return False
            
    async def add_object_labels(self, 
                               frame_id: str, 
                               session_id: str,
                               object_labels: List[ObjectLabel]) -> bool:
        """添加对象级标签"""
        try:
            frame_labels = []
            for obj_label in object_labels:
                frame_label = FrameLabel(
                    frame_id=frame_id,
                    session_id=session_id,
                    label_type=LabelType.OBJECT_LEVEL,
                    category=obj_label.category,
                    value=LabelValue(
                        value=obj_label.object_id,
                        confidence=obj_label.confidence,
                        metadata=obj_label.attributes
                    ),
                    spatial_info={
                        'bounding_box': obj_label.bounding_box.dict(),
                        'object_id': obj_label.object_id
                    }
                )
                frame_labels.append(frame_label)
                
            return await self.add_labels(frame_id, [label.dict() for label in frame_labels])
            
        except Exception as e:
            logger.error(f"Failed to add object labels: {e}")
            return False
            
    async def add_behavior_labels(self, 
                                 session_id: str,
                                 behavior_labels: List[BehaviorLabel]) -> bool:
        """添加行为级标签"""
        try:
            # 行为标签需要添加到多个帧
            for behavior in behavior_labels:
                for frame_idx in range(behavior.start_frame, behavior.end_frame + 1):
                    frame_id = f"{session_id}_frame_{frame_idx:06d}"
                    
                    frame_label = FrameLabel(
                        frame_id=frame_id,
                        session_id=session_id,
                        label_type=LabelType.BEHAVIOR_LEVEL,
                        category=behavior.category,
                        value=LabelValue(
                            value=behavior.behavior_id,
                            confidence=behavior.confidence,
                            metadata=behavior.attributes
                        ),
                        temporal_info={
                            'start_frame': behavior.start_frame,
                            'end_frame': behavior.end_frame,
                            'participants': behavior.participants
                        }
                    )
                    
                    await self.add_labels(frame_id, [frame_label.dict()])
                    
            return True
            
        except Exception as e:
            logger.error(f"Failed to add behavior labels: {e}")
            return False
            
    async def _store_labels_to_clickhouse(self, frame_labels: List[FrameLabel]):
        """存储标签到ClickHouse"""
        records = []
        for label in frame_labels:
            records.append({
                'session_id': label.session_id,
                'frame_id': label.frame_id,
                'label_type': label.label_type.value,
                'label_category': label.category.value,
                'label_value': str(label.value.value),
                'confidence': label.value.confidence,
                'created_at': label.created_at
            })
            
        self.clickhouse_client.insert('frame_labels', records)
        
    async def _store_labels_to_elasticsearch(self, frame_labels: List[FrameLabel]):
        """存储标签到Elasticsearch"""
        actions = []
        for label in frame_labels:
            doc = {
                'frame_id': label.frame_id,
                'session_id': label.session_id,
                'label_type': label.label_type.value,
                'category': label.category.value,
                'value': str(label.value.value),
                'confidence': label.value.confidence,
                'spatial_info': label.spatial_info,
                'temporal_info': label.temporal_info,
                'created_at': label.created_at.isoformat(),
                'created_by': label.created_by
            }
            
            actions.append({
                '_index': 'frame_labels',
                '_id': f"{label.frame_id}_{label.label_type.value}_{label.category.value}",
                '_source': doc
            })
            
        if actions:
            await self.es_client.bulk(body=actions)
            
    async def query_labels(self, 
                          session_ids: Optional[List[str]] = None,
                          label_types: Optional[List[LabelType]] = None,
                          categories: Optional[List[LabelCategory]] = None,
                          confidence_threshold: float = 0.0,
                          spatial_filter: Optional[Dict[str, Any]] = None,
                          temporal_filter: Optional[Dict[str, Any]] = None,
                          limit: int = 100) -> List[Dict[str, Any]]:
        """查询标签"""
        try:
            # 构建Elasticsearch查询
            query = {"bool": {"must": []}}
            
            # 会话ID过滤
            if session_ids:
                query["bool"]["must"].append({
                    "terms": {"session_id": session_ids}
                })
                
            # 标签类型过滤
            if label_types:
                query["bool"]["must"].append({
                    "terms": {"label_type": [t.value for t in label_types]}
                })
                
            # 类别过滤
            if categories:
                query["bool"]["must"].append({
                    "terms": {"category": [c.value for c in categories]}
                })
                
            # 置信度过滤
            if confidence_threshold > 0:
                query["bool"]["must"].append({
                    "range": {"confidence": {"gte": confidence_threshold}}
                })
                
            # 空间过滤
            if spatial_filter:
                if 'bounding_box' in spatial_filter:
                    bbox = spatial_filter['bounding_box']
                    query["bool"]["must"].append({
                        "nested": {
                            "path": "spatial_info.bounding_box",
                            "query": {
                                "bool": {
                                    "must": [
                                        {"range": {"spatial_info.bounding_box.x": {"gte": bbox['x']}}},
                                        {"range": {"spatial_info.bounding_box.y": {"gte": bbox['y']}}},
                                        {"range": {"spatial_info.bounding_box.x": {"lte": bbox['x'] + bbox['width']}}},
                                        {"range": {"spatial_info.bounding_box.y": {"lte": bbox['y'] + bbox['height']}}}
                                    ]
                                }
                            }
                        }
                    })
                    
            # 时间过滤
            if temporal_filter:
                if 'start_time' in temporal_filter and 'end_time' in temporal_filter:
                    query["bool"]["must"].append({
                        "range": {
                            "created_at": {
                                "gte": temporal_filter['start_time'],
                                "lte": temporal_filter['end_time']
                            }
                        }
                    })
                    
            # 执行查询
            response = await self.es_client.search(
                index="frame_labels",
                body={
                    "query": query,
                    "size": limit,
                    "sort": [{"created_at": {"order": "desc"}}]
                }
            )
            
            # 解析结果
            results = []
            for hit in response['hits']['hits']:
                source = hit['_source']
                results.append({
                    'frame_id': source['frame_id'],
                    'session_id': source['session_id'],
                    'label_type': source['label_type'],
                    'category': source['category'],
                    'value': source['value'],
                    'confidence': source['confidence'],
                    'spatial_info': source.get('spatial_info'),
                    'temporal_info': source.get('temporal_info'),
                    'created_at': source['created_at']
                })
                
            return results
            
        except Exception as e:
            logger.error(f"Failed to query labels: {e}")
            return []
            
    async def get_frame_labels(self, frame_id: str) -> List[Dict[str, Any]]:
        """获取指定帧的所有标签"""
        try:
            response = await self.es_client.search(
                index="frame_labels",
                body={
                    "query": {"term": {"frame_id": frame_id}},
                    "size": 1000
                }
            )
            
            results = []
            for hit in response['hits']['hits']:
                source = hit['_source']
                results.append({
                    'label_type': source['label_type'],
                    'category': source['category'],
                    'value': source['value'],
                    'confidence': source['confidence'],
                    'spatial_info': source.get('spatial_info'),
                    'temporal_info': source.get('temporal_info')
                })
                
            return results
            
        except Exception as e:
            logger.error(f"Failed to get frame labels: {e}")
            return []
            
    async def get_objects_in_frame(self, frame_id: str) -> List[ObjectLabel]:
        """获取帧中的所有对象"""
        try:
            labels = await self.query_labels(
                label_types=[LabelType.OBJECT_LEVEL],
                limit=1000
            )
            
            objects = []
            for label in labels:
                if label['spatial_info'] and 'bounding_box' in label['spatial_info']:
                    bbox_data = label['spatial_info']['bounding_box']
                    bbox = BoundingBox(
                        x=bbox_data['x'],
                        y=bbox_data['y'],
                        width=bbox_data['width'],
                        height=bbox_data['height']
                    )
                    
                    obj = ObjectLabel(
                        object_id=label['value'],
                        category=LabelCategory(label['category']),
                        bounding_box=bbox,
                        confidence=label['confidence'],
                        attributes=label.get('spatial_info', {}).get('metadata', {})
                    )
                    objects.append(obj)
                    
            return objects
            
        except Exception as e:
            logger.error(f"Failed to get objects in frame: {e}")
            return []
            
    async def get_behaviors_in_session(self, session_id: str) -> List[BehaviorLabel]:
        """获取会话中的所有行为"""
        try:
            labels = await self.query_labels(
                session_ids=[session_id],
                label_types=[LabelType.BEHAVIOR_LEVEL],
                limit=1000
            )
            
            # 按行为ID分组
            behavior_groups = {}
            for label in labels:
                behavior_id = label['value']
                if behavior_id not in behavior_groups:
                    behavior_groups[behavior_id] = {
                        'behavior_id': behavior_id,
                        'category': LabelCategory(label['category']),
                        'confidence': label['confidence'],
                        'attributes': label.get('temporal_info', {}).get('metadata', {}),
                        'participants': label.get('temporal_info', {}).get('participants', []),
                        'frames': []
                    }
                    
                # 从帧ID中提取帧索引
                frame_id = label['frame_id']
                if '_frame_' in frame_id:
                    frame_idx = int(frame_id.split('_frame_')[1])
                    behavior_groups[behavior_id]['frames'].append(frame_idx)
                    
            # 转换为BehaviorLabel对象
            behaviors = []
            for behavior_data in behavior_groups.values():
                if behavior_data['frames']:
                    behavior = BehaviorLabel(
                        behavior_id=behavior_data['behavior_id'],
                        category=behavior_data['category'],
                        start_frame=min(behavior_data['frames']),
                        end_frame=max(behavior_data['frames']),
                        participants=behavior_data['participants'],
                        confidence=behavior_data['confidence'],
                        attributes=behavior_data['attributes']
                    )
                    behaviors.append(behavior)
                    
            return behaviors
            
        except Exception as e:
            logger.error(f"Failed to get behaviors in session: {e}")
            return []
            
    async def update_label_confidence(self, 
                                    frame_id: str, 
                                    label_type: LabelType,
                                    category: LabelCategory,
                                    new_confidence: float) -> bool:
        """更新标签置信度"""
        try:
            # 更新Elasticsearch
            await self.es_client.update_by_query(
                index="frame_labels",
                body={
                    "query": {
                        "bool": {
                            "must": [
                                {"term": {"frame_id": frame_id}},
                                {"term": {"label_type": label_type.value}},
                                {"term": {"category": category.value}}
                            ]
                        }
                    },
                    "script": {
                        "source": "ctx._source.confidence = params.new_confidence",
                        "params": {"new_confidence": new_confidence}
                    }
                }
            )
            
            # 更新ClickHouse
            self.clickhouse_client.command(f"""
                ALTER TABLE frame_labels 
                UPDATE confidence = {new_confidence}
                WHERE frame_id = '{frame_id}' 
                AND label_type = '{label_type.value}' 
                AND label_category = '{category.value}'
            """)
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to update label confidence: {e}")
            return False
            
    async def delete_labels(self, 
                           frame_id: str,
                           label_types: Optional[List[LabelType]] = None,
                           categories: Optional[List[LabelCategory]] = None) -> bool:
        """删除标签"""
        try:
            # 构建查询条件
            query = {"bool": {"must": [{"term": {"frame_id": frame_id}}]}}
            
            if label_types:
                query["bool"]["must"].append({
                    "terms": {"label_type": [t.value for t in label_types]}
                })
                
            if categories:
                query["bool"]["must"].append({
                    "terms": {"category": [c.value for c in categories]}
                })
                
            # 从Elasticsearch删除
            await self.es_client.delete_by_query(
                index="frame_labels",
                body={"query": query}
            )
            
            # 从ClickHouse删除
            conditions = [f"frame_id = '{frame_id}'"]
            if label_types:
                types_str = "', '".join([t.value for t in label_types])
                conditions.append(f"label_type IN ('{types_str}')")
            if categories:
                cats_str = "', '".join([c.value for c in categories])
                conditions.append(f"label_category IN ('{cats_str}')")
                
            where_clause = " AND ".join(conditions)
            self.clickhouse_client.command(f"""
                ALTER TABLE frame_labels 
                DELETE WHERE {where_clause}
            """)
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete labels: {e}")
            return False