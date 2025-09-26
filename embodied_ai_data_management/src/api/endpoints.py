"""
API端点
"""

from fastapi import APIRouter, HTTPException, Depends, Query, Body
from typing import List, Optional, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field

from ..core.data_manager import DataCollectionConfig
from ..core.label_manager import ObjectLabel, BehaviorLabel, LabelType, LabelCategory

# 创建路由器
data_router = APIRouter()
label_router = APIRouter()
retrieval_router = APIRouter()


def get_data_manager(request):
    """获取数据管理器依赖"""
    return request.app.state.data_manager


# 数据管理端点
@data_router.post("/sessions")
async def create_session(
    session_id: str = Body(..., description="会话ID"),
    modalities: List[str] = Body(default=["rgb", "depth"], description="数据模态"),
    fps: int = Body(default=30, description="采集帧率"),
    data_manager = Depends(get_data_manager)
):
    """创建新的数据采集会话"""
    try:
        config = DataCollectionConfig(
            session_id=session_id,
            modalities=modalities,
            fps=fps
        )
        
        result = await data_manager.start_collection(config)
        return {"session_id": result, "status": "started"}
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@data_router.delete("/sessions/{session_id}")
async def stop_session(
    session_id: str,
    data_manager = Depends(get_data_manager)
):
    """停止数据采集会话"""
    try:
        stats = await data_manager.stop_collection(session_id)
        return {"session_id": session_id, "status": "stopped", "stats": stats}
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@data_router.get("/sessions/{session_id}/stats")
async def get_session_stats(
    session_id: str,
    data_manager = Depends(get_data_manager)
):
    """获取会话统计信息"""
    try:
        stats = await data_manager.storage_manager.get_session_stats(session_id)
        return stats
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@data_router.get("/frames/{frame_id}")
async def get_frame_data(
    frame_id: str,
    session_id: str = Query(..., description="会话ID"),
    data_manager = Depends(get_data_manager)
):
    """获取帧数据"""
    try:
        frame_data = await data_manager.storage_manager.get_frame_data(session_id, frame_id)
        if frame_data is None:
            raise HTTPException(status_code=404, detail="Frame not found")
        return frame_data
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@data_router.post("/extract")
async def extract_training_data(
    query_params: Dict[str, Any] = Body(..., description="查询参数"),
    output_format: str = Body(default="hdf5", description="输出格式"),
    output_path: Optional[str] = Body(None, description="输出路径"),
    data_manager = Depends(get_data_manager)
):
    """提取训练数据"""
    try:
        result_path = await data_manager.extract_training_data(
            query_params=query_params,
            output_format=output_format,
            output_path=output_path
        )
        return {"output_path": result_path, "status": "success"}
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# 标签管理端点
class LabelRequest(BaseModel):
    """标签请求模型"""
    frame_id: str
    session_id: str
    label_type: str
    category: str
    value: Any
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    spatial_info: Optional[Dict[str, Any]] = None
    temporal_info: Optional[Dict[str, Any]] = None


@label_router.post("/frames/{frame_id}")
async def add_frame_labels(
    frame_id: str,
    labels: List[LabelRequest] = Body(..., description="标签列表"),
    data_manager = Depends(get_data_manager)
):
    """为帧添加标签"""
    try:
        label_data = [label.dict() for label in labels]
        success = await data_manager.label_manager.add_labels(frame_id, label_data)
        
        if success:
            return {"status": "success", "labels_added": len(labels)}
        else:
            raise HTTPException(status_code=400, detail="Failed to add labels")
            
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@label_router.get("/frames/{frame_id}")
async def get_frame_labels(
    frame_id: str,
    data_manager = Depends(get_data_manager)
):
    """获取帧的所有标签"""
    try:
        labels = await data_manager.label_manager.get_frame_labels(frame_id)
        return {"frame_id": frame_id, "labels": labels}
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@label_router.post("/objects")
async def add_object_labels(
    frame_id: str = Body(..., description="帧ID"),
    session_id: str = Body(..., description="会话ID"),
    objects: List[Dict[str, Any]] = Body(..., description="对象列表"),
    data_manager = Depends(get_data_manager)
):
    """添加对象级标签"""
    try:
        object_labels = []
        for obj_data in objects:
            obj = ObjectLabel(
                object_id=obj_data["object_id"],
                category=LabelCategory(obj_data["category"]),
                bounding_box=obj_data["bounding_box"],
                confidence=obj_data.get("confidence", 1.0),
                attributes=obj_data.get("attributes", {})
            )
            object_labels.append(obj)
            
        success = await data_manager.label_manager.add_object_labels(
            frame_id, session_id, object_labels
        )
        
        if success:
            return {"status": "success", "objects_added": len(object_labels)}
        else:
            raise HTTPException(status_code=400, detail="Failed to add object labels")
            
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@label_router.get("/objects/frames/{frame_id}")
async def get_objects_in_frame(
    frame_id: str,
    data_manager = Depends(get_data_manager)
):
    """获取帧中的所有对象"""
    try:
        objects = await data_manager.label_manager.get_objects_in_frame(frame_id)
        return {"frame_id": frame_id, "objects": [obj.dict() for obj in objects]}
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@label_router.post("/behaviors")
async def add_behavior_labels(
    session_id: str = Body(..., description="会话ID"),
    behaviors: List[Dict[str, Any]] = Body(..., description="行为列表"),
    data_manager = Depends(get_data_manager)
):
    """添加行为级标签"""
    try:
        behavior_labels = []
        for behavior_data in behaviors:
            behavior = BehaviorLabel(
                behavior_id=behavior_data["behavior_id"],
                category=LabelCategory(behavior_data["category"]),
                start_frame=behavior_data["start_frame"],
                end_frame=behavior_data["end_frame"],
                participants=behavior_data.get("participants", []),
                confidence=behavior_data.get("confidence", 1.0),
                attributes=behavior_data.get("attributes", {})
            )
            behavior_labels.append(behavior)
            
        success = await data_manager.label_manager.add_behavior_labels(
            session_id, behavior_labels
        )
        
        if success:
            return {"status": "success", "behaviors_added": len(behavior_labels)}
        else:
            raise HTTPException(status_code=400, detail="Failed to add behavior labels")
            
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@label_router.get("/behaviors/sessions/{session_id}")
async def get_behaviors_in_session(
    session_id: str,
    data_manager = Depends(get_data_manager)
):
    """获取会话中的所有行为"""
    try:
        behaviors = await data_manager.label_manager.get_behaviors_in_session(session_id)
        return {"session_id": session_id, "behaviors": [behavior.dict() for behavior in behaviors]}
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# 数据检索端点
class QueryRequest(BaseModel):
    """查询请求模型"""
    session_ids: Optional[List[str]] = None
    label_types: Optional[List[str]] = None
    categories: Optional[List[str]] = None
    values: Optional[List[str]] = None
    confidence_threshold: Optional[float] = None
    time_range: Optional[Dict[str, str]] = None
    modalities: Optional[List[str]] = None
    limit: int = Field(default=100, ge=1, le=10000)
    offset: int = Field(default=0, ge=0)


@retrieval_router.post("/query")
async def query_data(
    query: QueryRequest = Body(..., description="查询条件"),
    data_manager = Depends(get_data_manager)
):
    """查询数据"""
    try:
        # 转换时间范围
        time_range = None
        if query.time_range:
            start_time = datetime.fromisoformat(query.time_range["start"])
            end_time = datetime.fromisoformat(query.time_range["end"])
            time_range = (start_time, end_time)
            
        # 构建标签查询
        labels = None
        if any([query.label_types, query.categories, query.values, query.confidence_threshold]):
            labels = {
                "label_types": query.label_types,
                "categories": query.categories,
                "values": query.values,
                "confidence_threshold": query.confidence_threshold
            }
            
        results = await data_manager.query_data(
            session_ids=query.session_ids,
            labels=labels,
            time_range=time_range,
            modalities=query.modalities,
            limit=query.limit
        )
        
        return {
            "results": results,
            "total": len(results),
            "query": query.dict()
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@retrieval_router.post("/search/text")
async def search_by_text(
    query: str = Body(..., description="文本查询"),
    modality: str = Body(default="all", description="模态类型"),
    limit: int = Body(default=100, description="结果数量限制"),
    data_manager = Depends(get_data_manager)
):
    """基于文本的搜索"""
    try:
        results = await data_manager.retrieval_engine.search_by_text(
            text_query=query,
            modality=modality,
            limit=limit
        )
        
        return {
            "results": [
                {
                    "frame_id": result.frame_id,
                    "session_id": result.session_id,
                    "timestamp": result.timestamp.isoformat(),
                    "modalities": result.modalities,
                    "labels": result.labels,
                    "score": result.score
                }
                for result in results
            ],
            "total": len(results),
            "query": query
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@retrieval_router.get("/statistics")
async def get_statistics(
    session_ids: Optional[List[str]] = Query(None, description="会话ID列表"),
    start_time: Optional[str] = Query(None, description="开始时间"),
    end_time: Optional[str] = Query(None, description="结束时间"),
    data_manager = Depends(get_data_manager)
):
    """获取统计信息"""
    try:
        time_range = None
        if start_time and end_time:
            start_dt = datetime.fromisoformat(start_time)
            end_dt = datetime.fromisoformat(end_time)
            time_range = (start_dt, end_dt)
            
        stats = await data_manager.retrieval_engine.get_statistics(
            session_ids=session_ids,
            time_range=time_range
        )
        
        return stats
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@retrieval_router.delete("/cache")
async def clear_cache(
    data_manager = Depends(get_data_manager)
):
    """清理查询缓存"""
    try:
        await data_manager.retrieval_engine.clear_cache()
        return {"status": "success", "message": "Cache cleared"}
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))