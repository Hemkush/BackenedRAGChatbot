from pydantic import BaseModel, Field
from typing import List, Optional

class QueryRequest(BaseModel):
    query: str

class SourceDoc(BaseModel):
    page: int
    source: str
    snippet: str

class ReportContent(BaseModel):
    Summary: Optional[str] = ""
    KeyFindings: Optional[List[str]] = Field(default_factory=list, alias="Key Findings")
    Recommendations: Optional[List[str]] = Field(default_factory=list)
    Insights: Optional[str] = ""
class QueryResponse(BaseModel):
    result: ReportContent
    sources: List[SourceDoc]


