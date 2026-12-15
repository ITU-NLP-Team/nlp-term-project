"""LLM wiki: an Obsidian-style Markdown knowledge base built over each RETECO domain.

Instead of retrieving chunks from a vector store directly, an LLM first *compiles* the
corpus into interlinked wiki pages (concepts, entities, technologies, events and subtopic
summaries), each citing its source documents; retrieval then goes question -> wiki pages ->
the documents those pages cite. See :mod:`chronofuse.wiki.kb`.
"""
