## What I learned: Multi Query and RAG-Fusion

- **Multi Query** searches with several versions of a question and combines the results.
- **RAG-Fusion** also ranks the chunks, so the ones several searches agree on come first.
- **Clear question** ("What is Task Decomposition?"): 3 rewrites found 0 new chunks.
- **Vague question** ("How does it remember things?"): the best chunk came first in 3 of 4 searches, and one search missed it.
- **Limit:** a less relevant chunk still ranked 3rd, because agreement doesn't always mean relevance.
- **Decomposition** Answer the small questions, then put them together.
