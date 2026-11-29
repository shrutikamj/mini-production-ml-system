
from pydantic import BaseModel, Field, ConfigDict


class CustomerData(BaseModel):
    """Validated customer features for churn prediction."""

    model_config = ConfigDict(allow_inf_nan=False)

    Recency: int = Field(ge=0, le=179)
    Frequency: int = Field(ge=1, le=57)
    Monetary: float = Field(gt=0, le=84662.6454)
    AvgOrderValue: float = Field(gt=0, le=6958.1700)
