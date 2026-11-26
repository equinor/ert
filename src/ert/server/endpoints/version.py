import logging

from fastapi import APIRouter

from ert.server.common import get_storage_api_version

router = APIRouter(tags=["version"])
logger = logging.getLogger(__name__)


@router.get("/version")
def get_version() -> str:
    return get_storage_api_version()
