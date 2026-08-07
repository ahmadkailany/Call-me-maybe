from pydantic import BaseModel
from typing import Dict, Any

class ParameterDef(BaseModel):
    type: str

class ReturnDef(BaseModel):
    type: str

class FunctionDefinition(BaseModel):
    name: str
    description: str
    parameters: Dict[str, ParameterDef]
    returns: ReturnDef

class PromptCheck(BaseModel):
    prompt: str

class OutputResult(BaseModel):
    prompt: str
    name: str
    parameters: Dict[str, Any]