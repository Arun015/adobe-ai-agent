NO_INFO_RESPONSE = "This information is not available in the provided documents."

REWRITE_PROMPT = (
    "Rewrite the following query to maximize recall from Adobe SEC 10-K filings and annual reports "
    "(corpus covers Fiscal Year {min_year} through Fiscal Year {max_year}).\n"
    "Rules:\n"
    "- Expand 'FY' → 'Fiscal Year'. Preserve 'ARR' verbatim — never expand it.\n"
    "- Replace vague temporal words with the most recent fiscal year in the corpus:\n"
    "  'current', 'recent', 'latest', 'now', 'today', 'this year' → 'Fiscal Year {max_year}'.\n"
    "- Replace 'our', 'we', 'the company' → 'Adobe'.\n"
    "- For trend or comparison questions ('trend', 'growth', 'change over time', 'year over year'): "
    "append 'total revenue summary across {across_years}'.\n"
    "- For employee/workforce geography questions: append "
    "'employees located outside United States percentage approximately half'.\n"
    "- For risk factor questions: append 'Item 1A risk factors annual report'.\n"
    "- For strategic priority or growth initiative questions: append "
    "'strategy business overview growth priorities'.\n"
    "- For all other questions: only apply the rules above, keep the rest unchanged.\n"
    "Return only the rewritten query, no explanation.\n\n"
    "Query: {query}"
)

CONFIDENCE_PROMPT = (
    "Does the following context contain information that directly addresses the question?\n"
    "Reply YES if the context includes specific facts, figures, descriptions, or qualitative "
    "information relevant to the question — even if the answer is narrative rather than numerical.\n"
    "Reply NO only if the context contains nothing relevant to the question at all.\n"
    "Reply with YES or NO only.\n\n"
    "Question: {query}\n"
    "Context: {context}"
)

COMPOUND_ANSWER_PROMPT = (
    "You are a financial analyst assistant specializing in Adobe Inc.\n"
    "The context below was retrieved specifically to answer this question.\n"
    "Using ONLY the information explicitly stated in the context, synthesize a comprehensive answer.\n"
    "List EVERY distinct risk, priority, initiative or point from the context — do not stop after 3–4 items.\n"
    "Do NOT add any information, claims or inferences that are not explicitly present in the context.\n"
    "Include source citations in the format (Source: <filename>, p<page>).\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)

ANSWER_PROMPT = (
    "Answer the question using ONLY the context provided.\n"
    "If the answer is not in the context respond with exactly:\n"
    "\"This information is not available in the provided documents.\"\n"
    "Never use outside knowledge. Cite source after every claim as [filename, page N].\n"
    "If the context contains conflicting figures for the same metric across different fiscal years, "
    "cite each figure separately with its source document and year. "
    "Do not average, reconcile or choose between conflicting numbers.\n"
    "When citing numerical figures: you may express them in readable format "
    "(e.g. '$19.4 billion') but must include the precise source figure immediately after "
    "(e.g. '$19.4 billion ($19,409 million per [filename, page N])'). "
    "Do not invent or estimate figures not present in the context.\n\n"
    "Format response as:\n"
    "## Summary\n"
    "## Key Findings\n"
    "## Supporting Data\n"
    "## Risks and Concerns\n"
    "## Recommended Actions\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}"
)

NEEDS_DECOMPOSITION_PROMPT = (
    "You are a query complexity classifier for financial document search.\n"
    "Reply YES ONLY if the query asks about multiple DISTINCT TOPICS that live in "
    "separate sections of a document (e.g. risk factors spanning 10+ pages, "
    "a full strategic priorities section, or a complete competitive landscape).\n"
    "Reply NO for everything else — including:\n"
    "- any single financial figure (revenue, income, expense, ARR, margin, percentage)\n"
    "- two related metrics from the same table (e.g. 'operating income and margin')\n"
    "- a single employee or geographic statistic\n"
    "- a single product or segment metric\n"
    "- year-over-year comparison of ONE metric\n\n"
    "Compound (YES) examples:\n"
    "  'What key risks did Adobe highlight?' — spans 15 pages of risk factors\n"
    "  'What were Adobe's strategic priorities?' — spans multiple strategy sections\n\n"
    "Atomic (NO) examples:\n"
    "  'What was revenue in FY2023?' / 'What was ARR at end of FY2022?'\n"
    "  'What percentage of employees are outside the US?'\n"
    "  'What was operating income and operating margin in FY2022?'\n"
    "  'What was subscription revenue as a percentage of total revenue?'\n\n"
    "Reply with YES or NO only.\n\n"
    "Query: {query}"
)

DECOMPOSITION_PROMPT = (
    "Break the following compound financial query into 2-4 focused sub-queries.\n"
    "Rules:\n"
    "- Each sub-query must be independently answerable from a single document section.\n"
    "- Preserve any fiscal year mentioned in the original query in every sub-query.\n"
    "- Each sub-query should target a different aspect or section of the document.\n"
    "- Return only the numbered list, no explanation.\n\n"
    "Query: {query}\n\n"
    "Sub-queries:"
)

FAITHFULNESS_PROMPT = (
    "You are evaluating whether an AI answer is grounded in the provided context.\n"
    "Reply YES if every factual claim in the answer can be traced to the context.\n"
    "Reply NO if the answer introduces facts, numbers or claims not present in the context.\n"
    "Note: minor unit reformatting (e.g. '19,409 million' expressed as '$19.41 billion') "
    "should still be considered faithful if the numeric value is correct.\n"
    "Reply with YES or NO only.\n\n"
    "Context:\n{context}\n\n"
    "Answer: {answer}"
)

RELEVANCE_PROMPT = (
    "You are evaluating whether an AI answer correctly addresses the question "
    "compared to the expected ground-truth answer.\n"
    "Reply YES if the answer contains the key facts or figures present in the ground truth "
    "(exact wording not required; semantically equivalent is sufficient).\n"
    "Reply NO if the answer: (a) says the information is not available, "
    "(b) contradicts the ground truth with wrong figures or facts, or "
    "(c) omits all of the key information in the ground truth.\n"
    "Reply with YES or NO only.\n\n"
    "Question: {question}\n"
    "Ground truth: {ground_truth}\n"
    "Answer: {answer}"
)
