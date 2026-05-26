from typing import Dict, List, Optional

try:
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_openai import ChatOpenAI
    from langchain_openai import OpenAIEmbeddings
    from ragas import SingleTurnSample
    from ragas.metrics import BleuScore, NonLLMContextPrecisionWithReference, ResponseRelevancy, Faithfulness, RougeScore
    from ragas import evaluate
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False

def evaluate_response_quality(question: str, answer: str, contexts: List[str], reference: Optional[str] = None) -> Dict[str, float]:
    """Evaluate response quality using RAGAS metrics"""
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS not available"}

    # TODO: Create evaluator LLM with model gpt-3.5-turbo
    evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-3.5-turbo"))
    # TODO: Create evaluator_embeddings with model test-embedding-3-small
    evaluator_embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small"))

    sample = SingleTurnSample(
        user_input=question,
        response=answer,
        retrieved_contexts=contexts if contexts else [""],
        reference=reference
    )

    # TODO: Define an instance for each metric to evaluate
    metrics = [
        ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
        Faithfulness(llm=evaluator_llm),
        BleuScore(),
        RougeScore(),
    ]

    # TODO: Evaluate the response using the metrics
    import asyncio
    import concurrent.futures

    async def _score_all():
        results = {}
        for metric in metrics:
            try:
                score = await metric.single_turn_ascore(sample)
                results[metric.name] = round(float(score), 4)
            except Exception:
                results[metric.name] = 0.0
        return results

    try:
        scores = asyncio.run(_score_all())
    except RuntimeError:
        with concurrent.futures.ThreadPoolExecutor() as pool:
            scores = pool.submit(asyncio.run, _score_all()).result()

    # TODO: Return the evaluation results
    return scores
