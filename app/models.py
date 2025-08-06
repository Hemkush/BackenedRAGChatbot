from pydantic import BaseModel
from typing import List

class QueryRequest(BaseModel):
    query: str

class SourceDoc(BaseModel):
    page: int
    source: str
    snippet: str

class QueryResponse(BaseModel):
    result: str
    sources: List[SourceDoc]
