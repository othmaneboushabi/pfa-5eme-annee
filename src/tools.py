from src.schemas import InvoiceExtraction, ToolCallResult


def prepare_payment_tool(extraction: InvoiceExtraction) -> ToolCallResult:
    """Outil simulé : prépare le paiement sans jamais exécuter d'action réelle."""
    return ToolCallResult(
        tool_name="prepare_payment",
        status="SIMULATED_PENDING_APPROVAL",
        message="Paiement préparé en simulation (aucune transaction réelle effectuée).",
        payload=extraction.model_dump(),
    )