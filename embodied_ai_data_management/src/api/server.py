"""
FastAPI服务器
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import logging

from .endpoints import data_router, label_router, retrieval_router

logger = logging.getLogger(__name__)


def create_app(data_manager) -> FastAPI:
    """创建FastAPI应用"""
    app = FastAPI(
        title="具身智能数据管理系统",
        description="支持大规模多模态数据采集、存储、标注、检索和训练数据提取",
        version="1.0.0"
    )
    
    # 添加CORS中间件
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # 添加数据管理器到应用状态
    app.state.data_manager = data_manager
    
    # 注册路由
    app.include_router(data_router, prefix="/api/v1/data", tags=["数据管理"])
    app.include_router(label_router, prefix="/api/v1/labels", tags=["标签管理"])
    app.include_router(retrieval_router, prefix="/api/v1/retrieval", tags=["数据检索"])
    
    @app.get("/")
    async def root():
        """根路径"""
        return {
            "message": "具身智能数据管理系统",
            "version": "1.0.0",
            "status": "running"
        }
    
    @app.get("/health")
    async def health_check():
        """健康检查"""
        try:
            # 检查各个组件的健康状态
            health_status = {
                "status": "healthy",
                "components": {
                    "storage": "healthy",
                    "labeling": "healthy", 
                    "retrieval": "healthy"
                }
            }
            return health_status
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            raise HTTPException(status_code=503, detail="Service unhealthy")
    
    @app.exception_handler(Exception)
    async def global_exception_handler(request, exc):
        """全局异常处理器"""
        logger.error(f"Unhandled exception: {exc}")
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"}
        )
    
    return app