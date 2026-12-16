from app.models.models import ChatHistoryRecord, UserRecord
from configs import database


def test_orm_models_map_user_and_chat_relationship():
    assert UserRecord.__tablename__ == "app_users"
    assert ChatHistoryRecord.__tablename__ == "chat_history"
    assert "user_id" in ChatHistoryRecord.__table__.c
    assert "hashed_password" in UserRecord.__table__.c
    assert ChatHistoryRecord.__table__.c.user_id.foreign_keys
    assert [column.name for column in UserRecord.__table__.primary_key.columns] == ["id"]


def test_ensure_auth_schema_creates_orm_tables(monkeypatch):
    observed = {}

    def create_all(bind, tables):
        observed["bind"] = bind
        observed["tables"] = {table.name for table in tables}

    engine = object()
    monkeypatch.setattr(database.Base.metadata, "create_all", create_all)
    monkeypatch.setattr(database, "get_engine", lambda config=None: engine)
    monkeypatch.setattr(database, "_ensure_user_id_primary_key", lambda config=None: None)
    monkeypatch.setattr(
        database, "_migrate_legacy_user_references", lambda config=None: None
    )

    database.ensure_auth_schema()

    assert observed["bind"] is engine
    assert observed["tables"] == {"app_users", "chat_history", "documents"}