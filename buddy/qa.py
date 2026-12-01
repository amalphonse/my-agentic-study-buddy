"""Conversational Q&A over your notes (the v1 "brain").

StudyBuddy owns the chat history itself (a list of (question, answer) pairs)
instead of using LangChain's deprecated memory classes. That makes history
easy to inspect, save, or hand to an orchestrator in v2.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.prompts import PromptTemplate

from buddy.retrieval import NotesRetriever, Passage

NOT_FOUND = "I'm sorry, but I couldn't find information about that in your lecture notes."

QA_TEMPLATE = """You are a helpful AI Smart Study Buddy. Use the following pieces of context \
from lecture notes to answer the question at the end.
Answer based *only* on the provided lecture notes context. Do not use external knowledge \
or make up information.
If the answer cannot be found in the context, or the context is empty or irrelevant, reply exactly:
"{not_found}"

Context from lecture notes:
{{context}}

Question: {{question}}
Helpful Answer from your lecture notes:""".format(not_found=NOT_FOUND)


@dataclass
class Answer:
    text: str
    sources: list[Passage] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return NOT_FOUND.lower()[:40] not in self.text.lower()


def build_llm(model: str, temperature: float = 0, callbacks=None, timeout: float | None = 45.0, max_tokens: int | None = None):
    from langchain_openai import ChatOpenAI

    # timeout + a small retry budget so a stuck provider call can't hold a server worker forever
    return ChatOpenAI(
        model=model, temperature=temperature, callbacks=callbacks, timeout=timeout, max_retries=2, max_tokens=max_tokens
    )


class StudyBuddy:
    """Ask questions about your notes; follow-ups use the session history."""

    def __init__(self, retriever: NotesRetriever, llm, subject: str | None = None):
        from langchain_classic.chains import ConversationalRetrievalChain

        self.retriever = retriever
        self.subject = subject
        self.history: list[tuple[str, str]] = []
        prompt = PromptTemplate(template=QA_TEMPLATE, input_variables=["context", "question"])
        # The chain first condenses (question + history) into a standalone query,
        # retrieves with it, then answers using the prompt above.
        self._chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=retriever.as_langchain_retriever(subject=subject),
            return_source_documents=True,
            combine_docs_chain_kwargs={"prompt": prompt},
        )

    def ask(self, question: str) -> Answer:
        result = self._chain.invoke({"question": question, "chat_history": self.history})
        answer = Answer(
            text=result["answer"].strip(),
            sources=[Passage.from_document(d) for d in result.get("source_documents", [])],
        )
        self.history.append((question, answer.text))
        return answer

    def reset(self) -> None:
        self.history.clear()
