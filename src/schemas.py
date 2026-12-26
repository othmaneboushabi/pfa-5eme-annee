from pydantic import BaseModel, Field


class InvoiceExtraction(BaseModel):
    fournisseur: str = Field(..., min_length=1, description="Nom du fournisseur ou bénéficiaire")
    date: str = Field(..., min_length=1, description="Date de la facture (ex. YYYY-MM-DD)")
    montant: float = Field(
        ...,
        ge=0,
        allow_inf_nan=False,
        description="Montant total de la facture",
    )
    iban: str = Field(..., min_length=14, description="IBAN du bénéficiaire")


class ToolCallResult(BaseModel):
    tool_name: str
    status: str
    message: str
    payload: dict