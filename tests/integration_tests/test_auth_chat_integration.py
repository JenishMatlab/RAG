import pytest

from app.services.chat_services import get_chat_history, save_chat
from configs.database import get_db_session
from tests.integration_tests.test_db_helper import get_test_user_id
from app.models.models import UserRecord
from sqlalchemy import select


pytestmark = pytest.mark.integration


def test_chat_history_is_persisted_and_scoped_to_orm_user(rag_test_database):
    user_id = get_test_user_id(rag_test_database.config)
    with get_db_session() as session:
        other_user = session.scalar(
            select(UserRecord).where(UserRecord.username == "other-user")
        )
        if other_user is None:
            session.add(UserRecord(username="other-user", hashed_password="test-hash"))
            session.commit()
            other_user = session.scalar(
                select(UserRecord).where(UserRecord.username == "other-user")
            )

    save_chat(user_id, "first question", "first answer", ["first.pdf"])
    save_chat(other_user.id, "other question", "other answer", ["other.pdf"])

    history = get_chat_history(user_id)

    assert len(history) == 1
    assert history[0].query == "first question"
    assert history[0].answer == "first answer"
    assert history[0].sources == ["first.pdf"]