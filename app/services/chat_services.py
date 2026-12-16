from sqlalchemy import desc, select

from app.models.models import ChatHistoryRecord
from configs.auth_config import ChatHistoryEntry
from configs.database import ensure_auth_schema, get_db_session


def save_chat(user_id: int, query: str, answer: str, sources: list[str]) -> None:
    ensure_auth_schema()
    with get_db_session() as session:
        session.add(
            ChatHistoryRecord(
                user_id=user_id,
                query=query,
                answer=answer,
                sources=sources,
            )
        )
        session.commit()


def get_chat_history(user_id: int) -> list[ChatHistoryEntry]:
    ensure_auth_schema()
    with get_db_session() as session:
        records = session.scalars(
            select(ChatHistoryRecord)
            .where(ChatHistoryRecord.user_id == user_id)
            .order_by(desc(ChatHistoryRecord.created_at), desc(ChatHistoryRecord.id))
        ).all()
        return [
            ChatHistoryEntry(
                id=record.id,
                query=record.query,
                answer=record.answer,
                sources=record.sources,
                created_at=record.created_at,
            )
            for record in records
        ]